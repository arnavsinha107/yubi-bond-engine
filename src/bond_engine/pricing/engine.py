from __future__ import annotations

from collections.abc import Sequence
from datetime import date
from decimal import Decimal

import numpy as np
import polars as pl

from bond_engine._core import (
    price_bond_decimal_exact,
    price_embedded_option_bond,
    price_portfolio_csr,
    solve_ytm,
)
from bond_engine.conventions.calendars import advance_business_days, year_fraction
from bond_engine.curves.term_structure import DiscountCurve, resolve_fimmda_spread_bps, shift_curve
from bond_engine.domain.models import (
    AuditPricingResult,
    BondAnalyticsResult,
    BondTermSheet,
    CashFlowSchedule,
    DayCountConvention,
    FimmdaSpreadMatrix,
)
from bond_engine.schedules.generator import build_cash_flow_schedule

DEFAULT_KRD_TENORS: tuple[float, ...] = (0.25, 0.5, 1.0, 2.0, 3.0, 5.0, 7.0, 10.0, 30.0)


def _neumaier_sum(values: np.ndarray) -> float:
    """Deterministic Neumaier compensated summation matching the Rust CSR reduction."""
    total = 0.0
    comp = 0.0
    for x in values:
        xf = float(x)
        if not np.isfinite(xf):
            continue
        t = total + xf
        if abs(total) >= abs(xf):
            comp += (total - t) + xf
        else:
            comp += (xf - t) + total
        total = t
    return total + comp


class BondPricingEngine:
    """Dual-path (128-bit Decimal Audit + Lock-free Rust CSR Parallel) Fixed-Income Engine."""

    def __init__(
        self,
        curve: DiscountCurve,
        valuation_date: date,
        *,
        projection_curve: DiscountCurve | None = None,
        fimmda_matrix: FimmdaSpreadMatrix | None = None,
        krd_tenors: tuple[float, ...] = DEFAULT_KRD_TENORS,
    ) -> None:
        self.curve = curve
        self.projection_curve = projection_curve or curve
        self.valuation_date = valuation_date
        self.fimmda_matrix = fimmda_matrix
        self.krd_tenors = krd_tenors
        self._krd_arr = np.asarray(krd_tenors, dtype=np.float64)
        self._curve_t, self._curve_r, self._interp_mode = curve.rust_grid()

    def build_schedule(self, term: BondTermSheet) -> CashFlowSchedule:
        settle = advance_business_days(self.valuation_date, term.settlement_lag_days, term.calendar)
        return build_cash_flow_schedule(
            term,
            self.valuation_date,
            settlement_date=settle,
            index_curve=self.projection_curve,
        )

    def price_audit_exact(
        self,
        term: BondTermSheet,
        ytm: Decimal | str,
        *,
        schedule: CashFlowSchedule | None = None,
        price_scale: int = 8,
        cash_scale: int = 2,
    ) -> AuditPricingResult:
        """Prices using 128-bit fixed-point `rust_decimal` for zero IEEE-754 settlement drift."""
        sched = schedule or self.build_schedule(term)
        cf_times = [f"{cf.time_years:.15f}" for cf in sched.cash_flows]
        cf_periods = [f"{cf.comp_periods:.15f}" for cf in sched.cash_flows]
        cf_amounts = [f"{cf.total_amount:.15f}" for cf in sched.cash_flows]
        ytm_str = str(ytm)
        freq = max(term.frequency, 2) if term.frequency == 0 else term.frequency

        dirty_s, clean_s, acc_s, proceeds_s = price_bond_decimal_exact(
            cf_times,
            cf_periods,
            cf_amounts,
            ytm_str,
            freq,
            term.compounding.rust_code,
            sched.accrued_interest_decimal,
            f"{term.face_value:.12f}",
            f"{term.notional:.12f}",
            price_scale,
            cash_scale,
        )
        dirty_d = Decimal(dirty_s)
        clean_d = Decimal(clean_s)
        acc_d = Decimal(acc_s)
        return AuditPricingResult(
            bond_id=term.bond_id,
            dirty_price=dirty_d,
            clean_price=clean_d,
            accrued_interest=acc_d,
            settlement_proceeds=Decimal(proceeds_s),
            invariant_dirty_eq_clean_plus_accrued=(dirty_d == clean_d + acc_d),
        )

    def _effective_spread_bps(self, term: BondTermSheet, sched: CashFlowSchedule) -> float:
        res_years = (
            sched.cash_flows[-1].time_years
            if sched.cash_flows
            else year_fraction(sched.settlement_date, term.maturity_date, DayCountConvention.ACT_365_FIXED)
        )
        return resolve_fimmda_spread_bps(self.fimmda_matrix, term.rating, res_years, term.credit_spread_bps)

    def price_single(self, term: BondTermSheet) -> BondAnalyticsResult:
        """Full single-bond analytics: curve PV, YTM, YTW, Z-spread, OAS/options, KRDs, parity."""
        sched = self.build_schedule(term)
        spread_bps = self._effective_spread_bps(term, sched)
        spread_dec = spread_bps * 1e-4

        cf_times = np.array([cf.time_years for cf in sched.cash_flows], dtype=np.float64)
        cf_periods = np.array([cf.comp_periods for cf in sched.cash_flows], dtype=np.float64)
        cf_amounts = np.array([cf.total_amount for cf in sched.cash_flows], dtype=np.float64)
        offsets = np.array([0, len(cf_amounts)], dtype=np.int64)
        accrued_arr = np.array([sched.accrued_interest], dtype=np.float64)
        faces_arr = np.array([term.face_value], dtype=np.float64)
        mkt_dirty = (
            term.market_clean_price + sched.accrued_interest
            if term.market_clean_price is not None
            else float("nan")
        )
        mkt_arr = np.array([mkt_dirty], dtype=np.float64)
        freq_val = 2 if term.frequency == 0 else term.frequency
        freqs_arr = np.array([freq_val], dtype=np.int32)
        modes_arr = np.array([term.compounding.rust_code], dtype=np.int32)
        spreads_arr = np.array([spread_dec], dtype=np.float64)

        (
            dirty_arr,
            clean_arr,
            ytm_arr,
            z_arr,
            mac_arr,
            mod_arr,
            conv_arr,
            dv01_arr,
            krd_mat,
            _,
            _,
        ) = price_portfolio_csr(
            offsets,
            cf_times,
            cf_periods,
            cf_amounts,
            accrued_arr,
            faces_arr,
            mkt_arr,
            freqs_arr,
            modes_arr,
            spreads_arr,
            self._curve_t,
            self._curve_r,
            self._interp_mode,
            self._krd_arr,
            1.0,
            True,
        )

        dirty = float(dirty_arr[0])
        clean = float(clean_arr[0])
        ytm = float(ytm_arr[0])
        z_spread_bps = float(z_arr[0]) * 10000.0
        mac_dur = float(mac_arr[0])
        mod_dur = float(mod_arr[0])
        conv = float(conv_arr[0])
        dv01 = float(dv01_arr[0])
        eff_dur = mod_dur
        eff_conv = conv
        opt_val = 0.0
        oas_bps = z_spread_bps

        # Embedded Option Lattice Pricing + OAS
        if term.call_schedule or term.put_schedule:
            mat_t = cf_times[-1]
            call_t = np.array(
                [
                    year_fraction(sched.settlement_date, c.effective_date, DayCountConvention.ACT_365_FIXED)
                    for c in term.call_schedule
                    if c.effective_date > sched.settlement_date
                ],
                dtype=np.float64,
            )
            call_k = np.array(
                [
                    c.strike_clean_price
                    for c in term.call_schedule
                    if c.effective_date > sched.settlement_date
                ],
                dtype=np.float64,
            )
            put_t = np.array(
                [
                    year_fraction(sched.settlement_date, p.effective_date, DayCountConvention.ACT_365_FIXED)
                    for p in term.put_schedule
                    if p.effective_date > sched.settlement_date
                ],
                dtype=np.float64,
            )
            put_k = np.array(
                [p.strike_clean_price for p in term.put_schedule if p.effective_date > sched.settlement_date],
                dtype=np.float64,
            )
            call_start = float(call_t[0]) if len(call_t) > 0 else 999.0
            put_start = float(put_t[0]) if len(put_t) > 0 else 999.0

            (
                opt_dirty,
                opt_clean,
                _str_dirty,
                _str_clean,
                opt_val,
                eff_dur,
                eff_conv,
                oas_bps,
            ) = price_embedded_option_bond(
                cf_times,
                cf_amounts,
                float(mat_t),
                sched.accrued_interest,
                self._curve_t,
                self._curve_r,
                self._interp_mode,
                term.option_vol_annual,
                96,
                spread_dec,
                term.market_clean_price,
                call_start,
                call_t,
                call_k,
                put_start,
                put_t,
                put_k,
            )
            if term.market_clean_price is None:
                dirty = opt_dirty
                clean = opt_clean
                ytm = float(
                    solve_ytm(
                        cf_times,
                        cf_periods,
                        cf_amounts,
                        dirty,
                        freq_val,
                        term.compounding.rust_code,
                        ytm,
                    )
                )

        # Compute Yield-to-Worst (YTW) across Call dates using exact coupon-on-call-date handling
        ref_dirty = dirty
        ytw = ytm
        ytw_label = "YTM"

        if term.call_schedule:
            for entry in term.call_schedule:
                if entry.effective_date <= sched.settlement_date:
                    continue
                sub_t: list[float] = []
                sub_p: list[float] = []
                sub_a: list[float] = []
                call_added = False
                for cf in sched.cash_flows:
                    if cf.scheduled_payment_date < entry.effective_date:
                        sub_t.append(cf.time_years)
                        sub_p.append(cf.comp_periods)
                        sub_a.append(cf.total_amount)
                    elif cf.scheduled_payment_date == entry.effective_date:
                        sub_t.append(cf.time_years)
                        sub_p.append(cf.comp_periods)
                        sub_a.append(cf.coupon_amount + entry.strike_clean_price)
                        call_added = True
                        break
                    else:
                        acc_dcf = year_fraction(
                            cf.accrual_start,
                            entry.effective_date,
                            term.day_count,
                            ref_start=cf.ref_start,
                            ref_end=cf.ref_end,
                            freq=freq_val,
                        )
                        acc_to_call = cf.outstanding_principal * cf.coupon_rate * acc_dcf
                        t_call = year_fraction(
                            sched.settlement_date,
                            entry.effective_date,
                            DayCountConvention.ACT_365_FIXED,
                        )
                        p_call = (
                            year_fraction(
                                sched.settlement_date,
                                entry.effective_date,
                                term.day_count,
                                ref_start=cf.ref_start,
                                ref_end=cf.ref_end,
                                freq=freq_val,
                            )
                            * freq_val
                        )
                        sub_t.append(t_call)
                        sub_p.append(p_call)
                        sub_a.append(acc_to_call + entry.strike_clean_price)
                        call_added = True
                        break

                if not call_added:
                    t_call = year_fraction(
                        sched.settlement_date,
                        entry.effective_date,
                        DayCountConvention.ACT_365_FIXED,
                    )
                    sub_t.append(t_call)
                    sub_p.append(t_call * freq_val)
                    sub_a.append(entry.strike_clean_price)

                try:
                    ytc = float(
                        solve_ytm(
                            np.asarray(sub_t, dtype=np.float64),
                            np.asarray(sub_p, dtype=np.float64),
                            np.asarray(sub_a, dtype=np.float64),
                            ref_dirty,
                            freq_val,
                            term.compounding.rust_code,
                            ytm,
                        )
                    )
                    if ytc < ytw:
                        ytw = ytc
                        ytw_label = f"YTC@{entry.effective_date.isoformat()}"
                except ValueError:
                    pass

        # Verify numerical parity against exact 128-bit Decimal engine
        audit_res = self.price_audit_exact(term, f"{ytm:.15f}", schedule=sched, price_scale=12)
        parity_diff = abs(float(audit_res.dirty_price) - dirty)

        # Analytical rate elasticity factors
        rate_elast = -mac_dur
        yield_elast = -ytm * mod_dur

        return BondAnalyticsResult(
            bond_id=term.bond_id,
            settlement_date=sched.settlement_date,
            dirty_price=dirty,
            clean_price=clean,
            accrued_interest=sched.accrued_interest,
            ytm=ytm,
            ytw=ytw,
            ytw_label=ytw_label,
            z_spread_bps=z_spread_bps,
            macaulay_duration=mac_dur,
            modified_duration=mod_dur,
            effective_duration=eff_dur,
            convexity=conv,
            effective_convexity=eff_conv,
            dv01_per_100=dv01,
            rate_elasticity_factor=rate_elast,
            yield_elasticity=yield_elast,
            embedded_option_value=opt_val,
            oas_bps=oas_bps,
            krd_tenors=self.krd_tenors,
            krd_values=tuple(float(x) for x in krd_mat[0]),
            audit_parity_abs_diff=parity_diff,
        )

    def compile_csr_batch(
        self,
        terms: Sequence[BondTermSheet],
    ) -> dict[str, np.ndarray]:
        """Compiles heterogeneous Python bond objects into contiguous CSR NumPy buffers."""
        n = len(terms)
        offsets = np.zeros(n + 1, dtype=np.int64)
        accrued = np.zeros(n, dtype=np.float64)
        faces = np.zeros(n, dtype=np.float64)
        mkt_dirty = np.full(n, np.nan, dtype=np.float64)
        freqs = np.zeros(n, dtype=np.int32)
        modes = np.zeros(n, dtype=np.int32)
        spreads = np.zeros(n, dtype=np.float64)

        all_t: list[float] = []
        all_p: list[float] = []
        all_a: list[float] = []

        for i, term in enumerate(terms):
            sched = self.build_schedule(term)
            spread_bps = self._effective_spread_bps(term, sched)
            accrued[i] = sched.accrued_interest
            faces[i] = term.face_value
            if term.market_clean_price is not None:
                mkt_dirty[i] = term.market_clean_price + sched.accrued_interest
            freqs[i] = 2 if term.frequency == 0 else term.frequency
            modes[i] = term.compounding.rust_code
            spreads[i] = spread_bps * 1e-4

            for cf in sched.cash_flows:
                all_t.append(cf.time_years)
                all_p.append(cf.comp_periods)
                all_a.append(cf.total_amount)
            offsets[i + 1] = len(all_a)

        return {
            "offsets": offsets,
            "cf_times": np.asarray(all_t, dtype=np.float64),
            "cf_comp_periods": np.asarray(all_p, dtype=np.float64),
            "cf_amounts": np.asarray(all_a, dtype=np.float64),
            "accrued_interests": accrued,
            "face_values": faces,
            "market_dirty_prices": mkt_dirty,
            "frequencies": freqs,
            "compounding_modes": modes,
            "credit_spreads": spreads,
        }

    def price_csr_buffers(
        self,
        buffers: dict[str, np.ndarray],
        *,
        compute_krd: bool = True,
    ) -> tuple[dict[str, np.ndarray], float, float]:
        (
            dirty,
            clean,
            ytm,
            z_spread,
            mac_dur,
            mod_dur,
            conv,
            dv01,
            krd_mat,
            total_dirty,
            total_dv01,
        ) = price_portfolio_csr(
            buffers["offsets"],
            buffers["cf_times"],
            buffers["cf_comp_periods"],
            buffers["cf_amounts"],
            buffers["accrued_interests"],
            buffers["face_values"],
            buffers["market_dirty_prices"],
            buffers["frequencies"],
            buffers["compounding_modes"],
            buffers["credit_spreads"],
            self._curve_t,
            self._curve_r,
            self._interp_mode,
            self._krd_arr,
            1.0,
            compute_krd,
        )
        return (
            {
                "dirty_price": dirty,
                "clean_price": clean,
                "ytm": ytm,
                "z_spread_bps": z_spread * 10000.0,
                "macaulay_duration": mac_dur,
                "modified_duration": mod_dur,
                "convexity": conv,
                "dv01_per_100": dv01,
                "krd_matrix": krd_mat,
            },
            float(total_dirty),
            float(total_dv01),
        )

    def price_batch_polars(
        self,
        terms: Sequence[BondTermSheet],
        *,
        compute_krd: bool = True,
    ) -> tuple[pl.DataFrame, float, float]:
        buffers = self.compile_csr_batch(terms)
        out, total_dirty, total_dv01 = self.price_csr_buffers(buffers, compute_krd=compute_krd)

        dirty = out["dirty_price"].copy()
        clean = out["clean_price"].copy()
        ytm = out["ytm"].copy()
        ytw = out["ytm"].copy()
        z_spread_bps = out["z_spread_bps"].copy()
        oas_bps = out["z_spread_bps"].copy()
        mac_dur = out["macaulay_duration"].copy()
        mod_dur = out["modified_duration"].copy()
        eff_dur = out["modified_duration"].copy()
        conv = out["convexity"].copy()
        eff_conv = out["convexity"].copy()
        dv01 = out["dv01_per_100"].copy()

        # Route any callable/puttable instruments through the Ho-Lee OAS lattice + YTW path
        has_options = False
        for i, term in enumerate(terms):
            if term.call_schedule or term.put_schedule:
                has_options = True
                opt_res = self.price_single(term)
                dirty[i] = opt_res.dirty_price
                clean[i] = opt_res.clean_price
                ytm[i] = opt_res.ytm
                ytw[i] = opt_res.ytw
                z_spread_bps[i] = opt_res.z_spread_bps
                oas_bps[i] = opt_res.oas_bps
                mac_dur[i] = opt_res.macaulay_duration
                mod_dur[i] = opt_res.modified_duration
                eff_dur[i] = opt_res.effective_duration
                conv[i] = opt_res.convexity
                eff_conv[i] = opt_res.effective_convexity
                dv01[i] = opt_res.dv01_per_100

        if has_options:
            total_dirty = _neumaier_sum(dirty)
            total_dv01 = _neumaier_sum(dv01)

        df = pl.DataFrame(
            {
                "bond_id": [t.bond_id for t in terms],
                "issuer": [t.issuer for t in terms],
                "rating": [t.rating for t in terms],
                "day_count": [t.day_count.value for t in terms],
                "dirty_price": dirty,
                "clean_price": clean,
                "accrued_interest": buffers["accrued_interests"],
                "ytm": ytm,
                "ytw": ytw,
                "z_spread_bps": z_spread_bps,
                "oas_bps": oas_bps,
                "macaulay_duration": mac_dur,
                "modified_duration": mod_dur,
                "effective_duration": eff_dur,
                "convexity": conv,
                "effective_convexity": eff_conv,
                "dv01_per_100": dv01,
            }
        )
        return df, total_dirty, total_dv01

    def analyze_dual_curve_frn_basis(
        self,
        term: BondTermSheet,
        *,
        bump_bps: float = 1.0,
    ) -> dict[str, float]:
        """
        Decomposes Floating-Rate Note sensitivity across independent Discount (OIS)
        and Projection (IBOR/MIBOR) curves:
        - `discount_dv01_per_100`: sensitivity to +1bp shift in OIS discount curve alone.
        - `projection_dv01_per_100`: sensitivity to +1bp shift in forward projection curve alone.
        - `net_parallel_dv01_per_100`: net DV01 under simultaneous +1bp macro shock
          (cancels to ~time-to-next-reset!).
        - `basis_dv01_per_100`: sensitivity to +1bp widening of (Projection - Discount) basis.
        """
        base = self.price_single(term)

        disc_up = BondPricingEngine(
            shift_curve(self.curve, parallel_bps=bump_bps),
            self.valuation_date,
            projection_curve=self.projection_curve,
            fimmda_matrix=self.fimmda_matrix,
        ).price_single(term)
        disc_dn = BondPricingEngine(
            shift_curve(self.curve, parallel_bps=-bump_bps),
            self.valuation_date,
            projection_curve=self.projection_curve,
            fimmda_matrix=self.fimmda_matrix,
        ).price_single(term)
        scale_100 = 100.0 / term.face_value if term.face_value > 0.0 else 1.0
        discount_dv01 = ((disc_dn.dirty_price - disc_up.dirty_price) / (2.0 * bump_bps)) * scale_100

        proj_up = BondPricingEngine(
            self.curve,
            self.valuation_date,
            projection_curve=shift_curve(self.projection_curve, parallel_bps=bump_bps),
            fimmda_matrix=self.fimmda_matrix,
        ).price_single(term)
        proj_dn = BondPricingEngine(
            self.curve,
            self.valuation_date,
            projection_curve=shift_curve(self.projection_curve, parallel_bps=-bump_bps),
            fimmda_matrix=self.fimmda_matrix,
        ).price_single(term)
        projection_dv01 = ((proj_dn.dirty_price - proj_up.dirty_price) / (2.0 * bump_bps)) * scale_100

        both_up = BondPricingEngine(
            shift_curve(self.curve, parallel_bps=bump_bps),
            self.valuation_date,
            projection_curve=shift_curve(self.projection_curve, parallel_bps=bump_bps),
            fimmda_matrix=self.fimmda_matrix,
        ).price_single(term)
        both_dn = BondPricingEngine(
            shift_curve(self.curve, parallel_bps=-bump_bps),
            self.valuation_date,
            projection_curve=shift_curve(self.projection_curve, parallel_bps=-bump_bps),
            fimmda_matrix=self.fimmda_matrix,
        ).price_single(term)
        net_parallel_dv01 = ((both_dn.dirty_price - both_up.dirty_price) / (2.0 * bump_bps)) * scale_100

        eff_reset_dur = (
            (net_parallel_dv01 / scale_100) / (base.dirty_price * 1e-4) if base.dirty_price > 0 else 0.0
        )
        return {
            "dirty_price": base.dirty_price,
            "clean_price": base.clean_price,
            "discount_dv01_per_100": discount_dv01,
            "projection_dv01_per_100": projection_dv01,
            "net_parallel_dv01_per_100": net_parallel_dv01,
            "basis_dv01_per_100": -projection_dv01,
            "effective_reset_duration": eff_reset_dur,
        }
