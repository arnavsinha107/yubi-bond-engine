from datetime import date

import numpy as np
import pytest

from bond_engine._core import solve_ytm
from bond_engine.curves.term_structure import bootstrap_curve
from bond_engine.domain.models import (
    BondTermSheet,
    BusinessDayConvention,
    CalendarName,
    CurveInterpolation,
    CurveNode,
    DayCountConvention,
    OptionScheduleEntry,
    YieldCurveSpec,
)
from bond_engine.pricing.engine import BondPricingEngine


def test_halley_brent_solver_extreme_yields() -> None:
    times = np.array([0.5, 1.0, 1.5, 2.0, 2.5, 3.0], dtype=np.float64)
    periods = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0], dtype=np.float64)
    amounts = np.array([4.0, 4.0, 4.0, 4.0, 4.0, 104.0], dtype=np.float64)

    for y_true in (-0.048, -0.015, 0.0, 0.075, 0.65, 1.40):
        pv = float(np.sum(amounts * np.power(1.0 + y_true / 2.0, -periods)))
        y_solved = solve_ytm(times, periods, amounts, pv, 2, 0, 0.06)
        assert y_solved == pytest.approx(y_true, abs=1e-11)


def test_callable_puttable_arbitrage_bounds_and_oas() -> None:
    val_date = date(2026, 12, 4)
    curve_spec = YieldCurveSpec(
        curve_id="UPWARD",
        as_of_date=val_date,
        interpolation=CurveInterpolation.LOG_LINEAR_DF,
        nodes=(
            CurveNode(tenor_years=0.5, rate=0.062, instrument="zero"),
            CurveNode(tenor_years=2.0, rate=0.066, instrument="zero"),
            CurveNode(tenor_years=5.0, rate=0.070, instrument="zero"),
            CurveNode(tenor_years=10.0, rate=0.073, instrument="zero"),
        ),
    )
    engine = BondPricingEngine(bootstrap_curve(curve_spec), val_date)

    bullet = BondTermSheet(
        bond_id="BULLET",
        issue_date=date(2025, 6, 15),
        maturity_date=date(2031, 6, 15),
        coupon_rate=0.09,
        frequency=2,
        day_count=DayCountConvention.ACT_ACT_SEBI,
        business_day_convention=BusinessDayConvention.SEBI_NCD,
        calendar=CalendarName.INDIA_RBI,
    )
    callable_b = bullet.model_copy(
        update={
            "bond_id": "CALLABLE",
            "call_schedule": (
                OptionScheduleEntry(effective_date=date(2028, 6, 15), strike_clean_price=100.0),
            ),
        }
    )
    puttable_b = bullet.model_copy(
        update={
            "bond_id": "PUTTABLE",
            "put_schedule": (
                OptionScheduleEntry(effective_date=date(2028, 6, 15), strike_clean_price=100.0),
            ),
        }
    )

    r_bul = engine.price_single(bullet)
    r_cal = engine.price_single(callable_b)
    r_put = engine.price_single(puttable_b)

    assert r_cal.dirty_price <= r_bul.dirty_price + 1e-3
    assert r_put.dirty_price >= r_bul.dirty_price - 1e-3
    assert r_cal.ytw <= r_cal.ytm + 1e-12
    assert r_cal.embedded_option_value > 0.0

    # OAS recovery check: feeding option clean price back must recover spread ~ 0 bps
    cal_with_mkt = callable_b.model_copy(update={"market_clean_price": r_cal.clean_price})
    r_oas = engine.price_single(cal_with_mkt)
    assert r_oas.oas_bps == pytest.approx(0.0, abs=0.5)


def test_krd_sum_approximates_effective_duration() -> None:
    val_date = date(2026, 12, 4)
    curve_spec = YieldCurveSpec(
        curve_id="KRD_TEST",
        as_of_date=val_date,
        nodes=(
            CurveNode(tenor_years=0.5, rate=0.065, instrument="zero"),
            CurveNode(tenor_years=5.0, rate=0.070, instrument="zero"),
            CurveNode(tenor_years=10.0, rate=0.073, instrument="zero"),
        ),
    )
    engine = BondPricingEngine(bootstrap_curve(curve_spec), val_date)
    b = BondTermSheet(
        bond_id="KRD-BOND",
        issue_date=date(2024, 1, 15),
        maturity_date=date(2034, 1, 15),
        coupon_rate=0.075,
        frequency=2,
        day_count=DayCountConvention.ACT_365_FIXED,
    )
    res = engine.price_single(b)
    # Continuous curve KRD sum equals continuous effective duration (~Macaulay Duration)
    assert sum(res.krd_values) == pytest.approx(res.macaulay_duration, abs=0.05)
    assert sum(res.krd_values) / (1.0 + res.ytm / b.frequency) == pytest.approx(
        res.modified_duration, abs=0.05
    )


def test_ytc_includes_call_date_coupon_exact_par() -> None:
    on_reset_date = date(2026, 12, 15)
    curve_spec = YieldCurveSpec(
        curve_id="YTC_FLAT",
        as_of_date=on_reset_date,
        nodes=(
            CurveNode(tenor_years=0.5, rate=0.07, instrument="zero"),
            CurveNode(tenor_years=10.0, rate=0.07, instrument="zero"),
        ),
    )
    engine = BondPricingEngine(bootstrap_curve(curve_spec), on_reset_date)
    callable_par = BondTermSheet(
        bond_id="YTC-PAR",
        issue_date=date(2024, 12, 15),
        maturity_date=date(2030, 12, 15),
        coupon_rate=0.085,
        frequency=2,
        day_count=DayCountConvention.ACT_ACT_ICMA,
        business_day_convention=BusinessDayConvention.UNADJUSTED,
        calendar=CalendarName.WEEKEND_ONLY,
        settlement_lag_days=0,
        market_clean_price=100.0,
        call_schedule=(OptionScheduleEntry(effective_date=date(2028, 12, 15), strike_clean_price=100.0),),
    )
    res = engine.price_single(callable_par)
    assert res.clean_price == pytest.approx(100.0, abs=1e-12)
    assert res.ytm == pytest.approx(0.085, abs=1e-9)
    assert res.ytw == pytest.approx(0.085, abs=1e-9)
