from datetime import date, timedelta

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from bond_engine.curves.term_structure import bootstrap_curve
from bond_engine.domain.models import (
    BondTermSheet,
    BusinessDayConvention,
    CalendarName,
    CurveInterpolation,
    CurveNode,
    DayCountConvention,
    YieldCurveSpec,
)
from bond_engine.pricing.engine import BondPricingEngine

VAL_DATE = date(2026, 12, 4)
CURVE = bootstrap_curve(
    YieldCurveSpec(
        curve_id="INV_CURVE",
        as_of_date=VAL_DATE,
        nodes=(
            CurveNode(tenor_years=0.5, rate=0.064, instrument="zero"),
            CurveNode(tenor_years=2.0, rate=0.068, instrument="zero"),
            CurveNode(tenor_years=5.0, rate=0.071, instrument="zero"),
            CurveNode(tenor_years=15.0, rate=0.074, instrument="zero"),
        ),
    )
)
ENGINE = BondPricingEngine(CURVE, VAL_DATE)


@settings(max_examples=80, deadline=None, derandomize=True)
@given(
    years=st.integers(min_value=2, max_value=15),
    issue_back_days=st.integers(min_value=30, max_value=700),
    coupon_rate=st.floats(min_value=0.01, max_value=0.16, allow_nan=False, allow_infinity=False),
    freq=st.sampled_from([1, 2, 4]),
    dc=st.sampled_from(
        [
            DayCountConvention.ACT_ACT_SEBI,
            DayCountConvention.ACT_ACT_ICMA,
            DayCountConvention.ACT_ACT_ISDA,
            DayCountConvention.ACT_365_FIXED,
            DayCountConvention.ACT_360,
            DayCountConvention.THIRTY_360_US,
            DayCountConvention.THIRTY_E_360,
        ]
    ),
    spread_bps=st.floats(min_value=-50.0, max_value=400.0, allow_nan=False, allow_infinity=False),
)
def test_core_financial_invariants_property(
    years: int,
    issue_back_days: int,
    coupon_rate: float,
    freq: int,
    dc: DayCountConvention,
    spread_bps: float,
) -> None:
    issue_d = VAL_DATE - timedelta(days=issue_back_days)
    mat_d = date(issue_d.year + years, issue_d.month, min(issue_d.day, 28))
    if mat_d <= VAL_DATE + timedelta(days=30):
        mat_d = date(VAL_DATE.year + 3, VAL_DATE.month, min(VAL_DATE.day, 28))

    term = BondTermSheet(
        bond_id="PROP-BOND",
        issue_date=issue_d,
        maturity_date=mat_d,
        coupon_rate=round(coupon_rate, 6),
        frequency=freq,
        day_count=dc,
        business_day_convention=BusinessDayConvention.UNADJUSTED,
        calendar=CalendarName.WEEKEND_ONLY,
        credit_spread_bps=round(spread_bps, 2),
    )

    res = ENGINE.price_single(term)

    # Invariant 1: Settlement accounting identity Dirty == Clean + Accrued
    assert res.dirty_price == pytest.approx(res.clean_price + res.accrued_interest, abs=1e-12)

    # Invariant 2: Dual-path Rust Decimal vs CSR f64 numerical parity (< 1e-10)
    assert res.audit_parity_abs_diff < 1e-10

    # Invariant 3: Exact Decimal identity Dirty_dec == Clean_dec + Accrued_dec
    audit = ENGINE.price_audit_exact(term, f"{res.ytm:.12f}")
    assert audit.invariant_dirty_eq_clean_plus_accrued

    # Invariant 4: Monotonicity & positive convexity for positive-CF option-free bonds
    assert res.modified_duration > 0.0
    assert res.convexity > 0.0
    assert res.dv01_per_100 > 0.0

    # Invariant 5: Zero-rate conservation: at y=0, dirty price == exact sum of undiscounted CFs
    sched = ENGINE.build_schedule(term)
    audit_zero = ENGINE.price_audit_exact(term, "0", schedule=sched, price_scale=10)
    expected_sum = sum(cf.total_amount for cf in sched.cash_flows)
    assert float(audit_zero.dirty_price) == pytest.approx(expected_sum, abs=1e-7)


def test_par_identity_on_coupon_date_and_batch_determinism() -> None:
    # Invariant 6: On coupon date with flat y == coupon -> Price == Par (100.0)
    on_date = date(2026, 12, 15)
    term = BondTermSheet(
        bond_id="PAR-ID",
        issue_date=date(2024, 12, 15),
        maturity_date=date(2029, 12, 15),
        coupon_rate=0.08,
        frequency=2,
        day_count=DayCountConvention.ACT_ACT_ICMA,
        business_day_convention=BusinessDayConvention.UNADJUSTED,
        calendar=CalendarName.WEEKEND_ONLY,
        settlement_lag_days=0,
    )
    audit = ENGINE.price_audit_exact(
        term,
        "0.08",
        schedule=BondPricingEngine(CURVE, on_date).build_schedule(term),
        price_scale=10,
    )
    assert float(audit.dirty_price) == pytest.approx(100.0, abs=1e-10)
    assert float(audit.clean_price) == pytest.approx(100.0, abs=1e-10)

    # Invariant 7: Multi-threaded CSR batch bit-exact determinism across shuffled orderings
    bonds = [
        BondTermSheet(
            bond_id=f"DET-{i}",
            issue_date=date(2024, 1 + (i % 11), 15),
            maturity_date=date(2028 + (i % 6), 1 + (i % 11), 15),
            coupon_rate=0.06 + 0.002 * (i % 10),
            frequency=2 if i % 2 == 0 else 4,
            day_count=DayCountConvention.ACT_ACT_SEBI,
        )
        for i in range(40)
    ]
    buf1 = ENGINE.compile_csr_batch(bonds)
    buf2 = ENGINE.compile_csr_batch(list(reversed(bonds)))
    out1, tot1, dv1 = ENGINE.price_csr_buffers(buf1, compute_krd=True)
    out2, tot2, dv2 = ENGINE.price_csr_buffers(buf2, compute_krd=True)

    assert np.array_equal(out1["dirty_price"], out2["dirty_price"][::-1])
    assert np.array_equal(out1["ytm"], out2["ytm"][::-1])
    assert tot1 == pytest.approx(tot2, abs=1e-12)
    assert dv1 == pytest.approx(dv2, abs=1e-12)


@pytest.mark.parametrize(
    "interp",
    [CurveInterpolation.LOG_LINEAR_DF, CurveInterpolation.MONOTONE_CUBIC],
)
def test_bootstrapped_par_bonds_reprice_to_exact_par(interp: CurveInterpolation) -> None:
    spec = YieldCurveSpec(
        curve_id=f"BOOT_EXACT_{interp.value}",
        as_of_date=VAL_DATE,
        interpolation=interp,
        nodes=(
            CurveNode(tenor_years=0.25, rate=0.064, instrument="deposit"),
            CurveNode(tenor_years=0.50, rate=0.065, instrument="deposit"),
            CurveNode(tenor_years=1.0, rate=0.068, instrument="par_bond", frequency=2),
            CurveNode(tenor_years=2.0, rate=0.070, instrument="par_bond", frequency=2),
            CurveNode(tenor_years=5.0, rate=0.072, instrument="par_bond", frequency=2),
            CurveNode(tenor_years=10.0, rate=0.074, instrument="par_bond", frequency=2),
            CurveNode(tenor_years=30.0, rate=0.076, instrument="par_bond", frequency=2),
        ),
    )
    curve = bootstrap_curve(spec)
    for node in spec.nodes:
        if node.instrument == "par_bond":
            steps = round(node.tenor_years * node.frequency)
            c = node.rate / node.frequency
            pv = sum(c * curve.discount_factor(k / node.frequency) for k in range(1, steps + 1))
            pv += curve.discount_factor(node.tenor_years)
            assert pv * 100.0 == pytest.approx(100.0, abs=1e-10)
