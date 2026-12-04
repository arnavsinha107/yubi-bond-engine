from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt
from scipy.interpolate import PchipInterpolator

from bond_engine.domain.models import (
    BondValidationError,
    CurveInterpolation,
    FimmdaSpreadMatrix,
    YieldCurveSpec,
)


@dataclass(frozen=True)
class DiscountCurve:
    """Immutable bootstrapped continuous-zero yield curve with Rust-ready grid export."""

    curve_id: str
    interpolation: CurveInterpolation
    tenors: npt.NDArray[np.float64]
    zero_rates: npt.NDArray[np.float64]
    nss_params: dict[str, float] | None = None
    _pchip: PchipInterpolator | None = None

    def zero_rate(self, t: float) -> float:
        if t <= 0.0:
            return float(self.zero_rates[0])

        if self.interpolation == CurveInterpolation.NELSON_SIEGEL_SVENSSON and self.nss_params:
            return _eval_nss(t, self.nss_params)

        if self.interpolation == CurveInterpolation.MONOTONE_CUBIC and self._pchip is not None:
            t_clamped = min(max(t, float(self.tenors[0])), float(self.tenors[-1]))
            return float(self._pchip(t_clamped))

        # LOG_LINEAR_DF: linear in r(t) * t, flat zero rate outside knot bounds
        if t <= self.tenors[0]:
            return float(self.zero_rates[0])
        if t >= self.tenors[-1]:
            return float(self.zero_rates[-1])
        idx = int(np.searchsorted(self.tenors, t, side="right")) - 1
        t0, t1 = float(self.tenors[idx]), float(self.tenors[idx + 1])
        r0, r1 = float(self.zero_rates[idx]), float(self.zero_rates[idx + 1])
        w = (t - t0) / (t1 - t0)
        rt = (r0 * t0) + w * (r1 * t1 - r0 * t0)
        return rt / t

    def discount_factor(self, t: float) -> float:
        if t <= 0.0:
            return 1.0
        return math.exp(-self.zero_rate(t) * t)

    def forward_rate(self, t1: float, t2: float) -> float:
        """Simple annualized forward rate over [t1, t2] for FRN projection."""
        dt = t2 - t1
        if dt <= 1e-12:
            return self.zero_rate(t2)
        df1 = self.discount_factor(t1)
        df2 = self.discount_factor(t2)
        return (df1 / df2 - 1.0) / dt

    def rust_grid(self) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64], int]:
        """Exports curve knots (or dense PCHIP/NSS grid) for lock-free Rust CSR evaluation."""
        if self.interpolation == CurveInterpolation.LOG_LINEAR_DF:
            return self.tenors, self.zero_rates, 0

        # Sample dense 0.05y grid so Rust fast binary-search matches Python PCHIP/NSS to <1e-9
        dense_t = np.unique(
            np.concatenate(
                [
                    np.linspace(0.05, 10.0, 200),
                    np.linspace(10.5, 40.0, 60),
                    self.tenors if len(self.tenors) > 0 else np.array([1.0]),
                ]
            )
        ).astype(np.float64)
        dense_r = np.array([self.zero_rate(float(t)) for t in dense_t], dtype=np.float64)
        return dense_t, dense_r, 1


def _eval_nss(t: float, p: dict[str, float]) -> float:
    b0 = float(p["beta0"])
    b1 = float(p["beta1"])
    b2 = float(p["beta2"])
    b3 = float(p.get("beta3", 0.0))
    tau1 = max(float(p["tau1"]), 1e-6)
    tau2 = max(float(p.get("tau2", 1.0)), 1e-6)
    x1 = t / tau1
    x2 = t / tau2
    f1 = (1.0 - math.exp(-x1)) / x1 if x1 > 1e-8 else 1.0 - 0.5 * x1
    f2 = f1 - math.exp(-x1)
    f3 = ((1.0 - math.exp(-x2)) / x2 if x2 > 1e-8 else 1.0 - 0.5 * x2) - math.exp(-x2)
    return b0 + b1 * f1 + b2 * f2 + b3 * f3


def bootstrap_curve(spec: YieldCurveSpec) -> DiscountCurve:
    """Sequential exact bootstrapping from Deposit, Zero, and Par Bond quotes."""
    if spec.interpolation == CurveInterpolation.NELSON_SIEGEL_SVENSSON:
        tenors = np.array(
            [0.25, 0.5, 1.0, 2.0, 3.0, 5.0, 7.0, 10.0, 15.0, 20.0, 30.0],
            dtype=np.float64,
        )
        assert spec.nss_params is not None
        zeros = np.array([_eval_nss(float(t), spec.nss_params) for t in tenors], dtype=np.float64)
        return DiscountCurve(
            curve_id=spec.curve_id,
            interpolation=spec.interpolation,
            tenors=tenors,
            zero_rates=zeros,
            nss_params=spec.nss_params,
        )

    boot_t: list[float] = []
    boot_r: list[float] = []

    def _interp_prefix(t: float) -> float:
        if not boot_t:
            return 0.0
        if t <= boot_t[0]:
            return boot_r[0]
        if t >= boot_t[-1]:
            return boot_r[-1]
        for idx in range(len(boot_t) - 1):
            if boot_t[idx] <= t <= boot_t[idx + 1]:
                w = (t - boot_t[idx]) / (boot_t[idx + 1] - boot_t[idx])
                rt = boot_r[idx] * boot_t[idx] + w * (
                    boot_r[idx + 1] * boot_t[idx + 1] - boot_r[idx] * boot_t[idx]
                )
                return rt / t
        return boot_r[-1]

    for node in spec.nodes:
        t_n = node.tenor_years
        if node.instrument == "deposit":
            df = 1.0 / (1.0 + node.rate * t_n)
            if df <= 0.0:
                raise BondValidationError(f"Non-positive DF at deposit tenor {t_n}")
            r_cont = -math.log(df) / t_n
        elif node.instrument == "zero":
            r_cont = node.rate
        else:  # par_bond: sum_{k=1..m} (c/f)*DF(t_k) + DF(T) = 1.0
            f = node.frequency
            dt = 1.0 / f
            steps = max(1, round(t_n * f))
            c = node.rate / f
            known_pv = 0.0
            for k in range(1, steps):
                tk = k * dt
                rk = _interp_prefix(tk)
                known_pv += c * math.exp(-rk * tk)
            denom = 1.0 + c
            df_n = (1.0 - known_pv) / denom
            if df_n <= 0.0:
                raise BondValidationError(f"Par-bond bootstrap produced non-positive DF at tenor {t_n}")
            r_cont = -math.log(df_n) / t_n

        boot_t.append(t_n)
        boot_r.append(r_cont)

    tenors_arr = np.asarray(boot_t, dtype=np.float64)
    zeros_arr = np.asarray(boot_r, dtype=np.float64)
    pchip = (
        PchipInterpolator(tenors_arr, zeros_arr)
        if spec.interpolation == CurveInterpolation.MONOTONE_CUBIC
        else None
    )
    return DiscountCurve(
        curve_id=spec.curve_id,
        interpolation=spec.interpolation,
        tenors=tenors_arr,
        zero_rates=zeros_arr,
        _pchip=pchip,
    )


def resolve_fimmda_spread_bps(
    matrix: FimmdaSpreadMatrix | None,
    rating: str,
    residual_years: float,
    explicit_spread_bps: float,
) -> float:
    """Returns explicit spread if provided, otherwise interpolates FIMMDA rating-tenor matrix."""
    if explicit_spread_bps != 0.0 or matrix is None:
        return explicit_spread_bps
    row = matrix.spreads_bps_by_rating.get(rating)
    if row is None:
        return explicit_spread_bps
    return float(np.interp(residual_years, matrix.tenors, row))
