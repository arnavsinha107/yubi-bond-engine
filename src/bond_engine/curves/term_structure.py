from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt
from scipy.interpolate import PchipInterpolator
from scipy.optimize import brentq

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


def _solve_coupled_par_rate(
    boot_t: list[float],
    boot_r: list[float],
    t_n: float,
    c: float,
    known_pv: float,
    internal_ts: list[float],
    interpolation: CurveInterpolation,
) -> float:
    t_prev = boot_t[-1]
    rt_prev = boot_r[-1] * t_prev

    def _par_residual(r_cand: float) -> float:
        if interpolation == CurveInterpolation.MONOTONE_CUBIC:
            cand_t = np.asarray([*boot_t, t_n], dtype=np.float64)
            cand_r = np.asarray([*boot_r, r_cand], dtype=np.float64)
            pchip_cand = PchipInterpolator(cand_t, cand_r)
            pv_int = sum(c * math.exp(-float(pchip_cand(tk)) * tk) for tk in internal_ts)
        else:
            pv_int = 0.0
            rt_n = r_cand * t_n
            for tk in internal_ts:
                w = (tk - t_prev) / (t_n - t_prev)
                rt_k = rt_prev + w * (rt_n - rt_prev)
                pv_int += c * math.exp(-rt_k)
        return known_pv + pv_int + (1.0 + c) * math.exp(-r_cand * t_n) - 1.0

    try:
        return float(brentq(_par_residual, -0.10, 1.50, xtol=1e-14, rtol=1e-14))
    except ValueError as exc:
        raise BondValidationError(f"Par-bond coupled bootstrap failed to bracket at tenor {t_n}") from exc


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
        else:  # par_bond: coupled root solve sum_{k=1..m} (c/f)*DF(t_k; r_n) + DF(T; r_n) = 1.0
            f = node.frequency
            dt = 1.0 / f
            steps = max(1, round(t_n * f))
            c = node.rate / f
            t_prev = boot_t[-1] if boot_t else 0.0
            has_internal = any((k * dt) > t_prev + 1e-12 and (k * dt) < t_n - 1e-12 for k in range(1, steps))

            if not has_internal or not boot_t:
                known_pv = 0.0
                for k in range(1, steps):
                    tk = k * dt
                    rk = _interp_prefix(tk)
                    known_pv += c * math.exp(-rk * tk)
                df_n = (1.0 - known_pv) / (1.0 + c)
                if df_n <= 0.0:
                    raise BondValidationError(f"Par-bond bootstrap produced non-positive DF at tenor {t_n}")
                r_cont = -math.log(df_n) / t_n
            else:
                known_pv = 0.0
                internal_ts: list[float] = []
                for k in range(1, steps):
                    tk = k * dt
                    if tk <= t_prev + 1e-12:
                        rk = _interp_prefix(tk)
                        known_pv += c * math.exp(-rk * tk)
                    else:
                        internal_ts.append(tk)

                r_cont = _solve_coupled_par_rate(
                    boot_t,
                    boot_r,
                    t_n,
                    c,
                    known_pv,
                    internal_ts,
                    spec.interpolation,
                )

        boot_t.append(t_n)
        boot_r.append(r_cont)

    # Global fixed-point refinement for non-local interpolators (MONOTONE_CUBIC PCHIP):
    # adding knot n+1 slightly alters the PCHIP slope at knot n, so sweep until all
    # par-bond nodes reprice simultaneously to < 1e-13.
    if spec.interpolation == CurveInterpolation.MONOTONE_CUBIC and any(
        n.instrument == "par_bond" for n in spec.nodes
    ):
        for _sweep in range(8):
            max_delta = 0.0
            for idx, node in enumerate(spec.nodes):
                if node.instrument != "par_bond":
                    continue
                t_n = node.tenor_years
                f = node.frequency
                dt = 1.0 / f
                steps = max(1, round(t_n * f))
                c = node.rate / f
                ts_cf = [k * dt for k in range(1, steps + 1)]

                def _global_par_res(
                    r_cand: float,
                    idx_ref: int = idx,
                    ts_ref: list[float] = ts_cf,
                    c_ref: float = c,
                    t_ref: float = t_n,
                ) -> float:
                    cand_r = boot_r.copy()
                    cand_r[idx_ref] = r_cand
                    pchip_g = PchipInterpolator(np.asarray(boot_t), np.asarray(cand_r))
                    pv = sum(c_ref * math.exp(-float(pchip_g(tk)) * tk) for tk in ts_ref)
                    return pv + math.exp(-r_cand * t_ref) - 1.0

                r_new = float(brentq(_global_par_res, -0.10, 1.50, xtol=1e-14, rtol=1e-14))
                max_delta = max(max_delta, abs(r_new - boot_r[idx]))
                boot_r[idx] = r_new
            if max_delta < 1e-13:
                break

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


def shift_curve(
    curve: DiscountCurve,
    parallel_bps: float = 0.0,
    twist_2s10s_bps: float = 0.0,
) -> DiscountCurve:
    """
    Returns an immutable shifted DiscountCurve under a parallel shift and/or
    a 2s10s steepener/flattener twist (linearly ramping from -0.5*twist at <=2Y
    to +0.5*twist at >=10Y, pivoted at 6Y).
    """
    if parallel_bps == 0.0 and twist_2s10s_bps == 0.0:
        return curve

    base_tenors = (
        curve.tenors
        if twist_2s10s_bps == 0.0 and curve.interpolation == CurveInterpolation.LOG_LINEAR_DF
        else np.unique(
            np.concatenate(
                [
                    np.array([0.25, 0.5, 1.0, 2.0, 3.0, 5.0, 7.0, 10.0, 15.0, 20.0, 30.0]),
                    curve.tenors,
                ]
            )
        ).astype(np.float64)
    )

    def _twist_shift_bps(t: float) -> float:
        if twist_2s10s_bps == 0.0:
            return 0.0
        if t <= 2.0:
            return -0.5 * twist_2s10s_bps
        if t >= 10.0:
            return 0.5 * twist_2s10s_bps
        return (-0.5 + (t - 2.0) / 8.0) * twist_2s10s_bps

    shifted_zeros = np.array(
        [curve.zero_rate(float(t)) + (parallel_bps + _twist_shift_bps(float(t))) * 1e-4 for t in base_tenors],
        dtype=np.float64,
    )
    interp_out = (
        CurveInterpolation.MONOTONE_CUBIC
        if curve.interpolation == CurveInterpolation.MONOTONE_CUBIC
        else CurveInterpolation.LOG_LINEAR_DF
    )
    pchip = (
        PchipInterpolator(base_tenors, shifted_zeros)
        if interp_out == CurveInterpolation.MONOTONE_CUBIC
        else None
    )
    return DiscountCurve(
        curve_id=f"{curve.curve_id}_SHIFTED",
        interpolation=interp_out,
        tenors=base_tenors,
        zero_rates=shifted_zeros,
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
