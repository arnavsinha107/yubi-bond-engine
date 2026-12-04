from datetime import date

import pytest
import QuantLib as ql

from bond_engine.curves.term_structure import bootstrap_curve
from bond_engine.domain.models import (
    AmortizationEntry,
    BondTermSheet,
    BusinessDayConvention,
    CalendarName,
    CurveInterpolation,
    CurveNode,
    DayCountConvention,
    YieldCurveSpec,
)
from bond_engine.pricing.engine import BondPricingEngine


def _to_ql_date(d: date) -> ql.Date:
    return ql.Date(d.day, d.month, d.year)


@pytest.mark.parametrize(
    ("dc_enum", "ql_dc"),
    [
        (DayCountConvention.ACT_365_FIXED, ql.Actual365Fixed()),
        (DayCountConvention.ACT_360, ql.Actual360()),
        (DayCountConvention.THIRTY_360_US, ql.Thirty360(ql.Thirty360.BondBasis)),
        (DayCountConvention.THIRTY_E_360, ql.Thirty360(ql.Thirty360.EurobondBasis)),
        (DayCountConvention.ACT_ACT_ISDA, ql.ActualActual(ql.ActualActual.ISDA)),
    ],
)
def test_fixed_bond_parity_with_quantlib(dc_enum: DayCountConvention, ql_dc: ql.DayCounter) -> None:
    val_date = date(2026, 12, 4)
    settle_date = date(2026, 12, 7)  # T+1 weekday

    ql_val = _to_ql_date(val_date)
    ql.Settings.instance().evaluationDate = ql_val

    term = BondTermSheet(
        bond_id=f"QL-PARITY-{dc_enum.value}",
        issue_date=date(2024, 3, 15),
        maturity_date=date(2031, 3, 15),
        coupon_rate=0.0785,
        frequency=2,
        day_count=dc_enum,
        business_day_convention=BusinessDayConvention.UNADJUSTED,
        calendar=CalendarName.WEEKEND_ONLY,
        settlement_lag_days=1,
        sebi_scheduled_ytp=False,
        market_clean_price=102.375,
    )

    # Flat continuous curve at 7.0%
    curve_spec = YieldCurveSpec(
        curve_id="FLAT_7",
        as_of_date=val_date,
        interpolation=CurveInterpolation.LOG_LINEAR_DF,
        nodes=(
            CurveNode(tenor_years=0.5, rate=0.07, instrument="zero"),
            CurveNode(tenor_years=10.0, rate=0.07, instrument="zero"),
        ),
    )
    curve = bootstrap_curve(curve_spec)
    engine = BondPricingEngine(curve, val_date)
    res = engine.price_single(term)

    # QuantLib oracle
    ql_sched = ql.Schedule(
        _to_ql_date(term.issue_date),
        _to_ql_date(term.maturity_date),
        ql.Period(ql.Semiannual),
        ql.NullCalendar(),
        ql.Unadjusted,
        ql.Unadjusted,
        ql.DateGeneration.Backward,
        False,
    )
    ql_bond = ql.FixedRateBond(1, 100.0, ql_sched, [term.coupon_rate], ql_dc)
    ql_settle = _to_ql_date(settle_date)
    ql_accrued = ql_bond.accruedAmount(ql_settle)
    ql_price = ql.BondPrice(term.market_clean_price, ql.BondPrice.Clean)
    ql_ytm = ql_bond.bondYield(ql_price, ql_dc, ql.Compounded, ql.Semiannual, ql_settle)
    ql_ir = ql.InterestRate(ql_ytm, ql_dc, ql.Compounded, ql.Semiannual)
    ql_mod_dur = ql.BondFunctions.duration(ql_bond, ql_ir, ql.Duration.Modified, ql_settle)
    ql_mac_dur = ql.BondFunctions.duration(ql_bond, ql_ir, ql.Duration.Macaulay, ql_settle)
    ql_conv = ql.BondFunctions.convexity(ql_bond, ql_ir, ql_settle)

    assert res.accrued_interest == pytest.approx(ql_accrued, abs=1e-9)
    assert res.ytm == pytest.approx(ql_ytm, abs=1e-9)
    assert res.modified_duration == pytest.approx(ql_mod_dur, abs=1e-8)
    assert res.macaulay_duration == pytest.approx(ql_mac_dur, abs=1e-8)
    assert res.convexity == pytest.approx(ql_conv, abs=1e-6)


def test_amortizing_bond_parity_with_quantlib() -> None:
    val_date = date(2026, 12, 4)
    settle_date = date(2026, 12, 7)
    ql.Settings.instance().evaluationDate = _to_ql_date(val_date)

    term = BondTermSheet(
        bond_id="AMORT-QL-PARITY",
        issue_date=date(2026, 6, 15),
        maturity_date=date(2028, 6, 15),
        coupon_rate=0.09,
        frequency=2,
        day_count=DayCountConvention.ACT_365_FIXED,
        business_day_convention=BusinessDayConvention.UNADJUSTED,
        calendar=CalendarName.WEEKEND_ONLY,
        settlement_lag_days=1,
        sebi_scheduled_ytp=False,
        market_clean_price=101.20,
        amortization_schedule=(
            AmortizationEntry(payment_date=date(2026, 12, 15), principal_fraction=0.25),
            AmortizationEntry(payment_date=date(2027, 6, 15), principal_fraction=0.25),
            AmortizationEntry(payment_date=date(2027, 12, 15), principal_fraction=0.25),
            AmortizationEntry(payment_date=date(2028, 6, 15), principal_fraction=0.25),
        ),
    )
    curve_spec = YieldCurveSpec(
        curve_id="FLAT_8",
        as_of_date=val_date,
        nodes=(
            CurveNode(tenor_years=0.5, rate=0.08, instrument="zero"),
            CurveNode(tenor_years=5.0, rate=0.08, instrument="zero"),
        ),
    )
    engine = BondPricingEngine(bootstrap_curve(curve_spec), val_date)
    res = engine.price_single(term)

    ql_sched = ql.Schedule(
        _to_ql_date(term.issue_date),
        _to_ql_date(term.maturity_date),
        ql.Period(ql.Semiannual),
        ql.NullCalendar(),
        ql.Unadjusted,
        ql.Unadjusted,
        ql.DateGeneration.Backward,
        False,
    )
    ql_bond = ql.AmortizingFixedRateBond(1, [100.0, 75.0, 50.0, 25.0], ql_sched, [0.09], ql.Actual365Fixed())
    ql_settle = _to_ql_date(settle_date)
    ql_acc = ql_bond.accruedAmount(ql_settle)
    ql_price = ql.BondPrice(101.20, ql.BondPrice.Clean)
    ql_ytm = ql_bond.bondYield(ql_price, ql.Actual365Fixed(), ql.Compounded, ql.Semiannual, ql_settle)

    assert res.accrued_interest == pytest.approx(ql_acc, abs=1e-9)
    assert res.ytm == pytest.approx(ql_ytm, abs=1e-9)


def test_icma_and_zero_coupon_parity_with_quantlib() -> None:
    val_date = date(2026, 12, 4)
    settle_date = date(2026, 12, 7)
    ql.Settings.instance().evaluationDate = _to_ql_date(val_date)
    ql_settle = _to_ql_date(settle_date)

    curve_spec = YieldCurveSpec(
        curve_id="FLAT_ICMA",
        as_of_date=val_date,
        nodes=(
            CurveNode(tenor_years=0.5, rate=0.07, instrument="zero"),
            CurveNode(tenor_years=10.0, rate=0.07, instrument="zero"),
        ),
    )
    engine = BondPricingEngine(bootstrap_curve(curve_spec), val_date)

    # 1. ACT/ACT_ICMA (QuantLib ActualActual.ISMA with schedule)
    icma_term = BondTermSheet(
        bond_id="QL-ICMA-PARITY",
        issue_date=date(2024, 3, 15),
        maturity_date=date(2031, 3, 15),
        coupon_rate=0.0785,
        frequency=2,
        day_count=DayCountConvention.ACT_ACT_ICMA,
        business_day_convention=BusinessDayConvention.UNADJUSTED,
        calendar=CalendarName.WEEKEND_ONLY,
        settlement_lag_days=1,
        sebi_scheduled_ytp=False,
        market_clean_price=102.375,
    )
    res_icma = engine.price_single(icma_term)

    ql_sched = ql.Schedule(
        _to_ql_date(icma_term.issue_date),
        _to_ql_date(icma_term.maturity_date),
        ql.Period(ql.Semiannual),
        ql.NullCalendar(),
        ql.Unadjusted,
        ql.Unadjusted,
        ql.DateGeneration.Backward,
        False,
    )
    ql_icma_dc = ql.ActualActual(ql.ActualActual.ISMA, ql_sched)
    ql_icma_bond = ql.FixedRateBond(1, 100.0, ql_sched, [icma_term.coupon_rate], ql_icma_dc)
    ql_icma_ytm = ql_icma_bond.bondYield(
        ql.BondPrice(102.375, ql.BondPrice.Clean), ql_icma_dc, ql.Compounded, ql.Semiannual, ql_settle
    )
    assert res_icma.accrued_interest == pytest.approx(ql_icma_bond.accruedAmount(ql_settle), abs=1e-9)
    assert res_icma.ytm == pytest.approx(ql_icma_ytm, abs=1e-9)

    # 2. ZeroCouponBond parity
    zero_term = BondTermSheet(
        bond_id="QL-ZERO-PARITY",
        issue_date=date(2026, 9, 1),
        maturity_date=date(2028, 9, 1),
        coupon_rate=0.0,
        frequency=0,
        day_count=DayCountConvention.ACT_365_FIXED,
        business_day_convention=BusinessDayConvention.UNADJUSTED,
        calendar=CalendarName.WEEKEND_ONLY,
        settlement_lag_days=1,
        sebi_scheduled_ytp=False,
        market_clean_price=87.50,
    )
    res_zero = engine.price_single(zero_term)
    ql_zero = ql.ZeroCouponBond(1, ql.NullCalendar(), 100.0, _to_ql_date(zero_term.maturity_date))
    ql_zero_ytm = ql_zero.bondYield(
        ql.BondPrice(87.50, ql.BondPrice.Clean),
        ql.Actual365Fixed(),
        ql.Compounded,
        ql.Semiannual,
        ql_settle,
    )
    assert res_zero.accrued_interest == 0.0
    assert res_zero.ytm == pytest.approx(ql_zero_ytm, abs=1e-9)
