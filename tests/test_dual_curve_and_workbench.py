from datetime import date

import pytest
from fastapi.testclient import TestClient

from bond_engine.curves.term_structure import bootstrap_curve
from bond_engine.domain.models import (
    BondTermSheet,
    BusinessDayConvention,
    CalendarName,
    CurveInterpolation,
    CurveNode,
    DayCountConvention,
    FloatingRateTerms,
    OptionScheduleEntry,
    YieldCurveSpec,
)
from bond_engine.pricing.engine import BondPricingEngine
from bond_engine.ui.webapp import app as web_app


def _make_dual_curves(val_date: date, basis_bps: float) -> tuple[YieldCurveSpec, YieldCurveSpec]:
    ois_spec = YieldCurveSpec(
        curve_id="OIS_DISC",
        as_of_date=val_date,
        interpolation=CurveInterpolation.LOG_LINEAR_DF,
        nodes=(
            CurveNode(tenor_years=0.25, rate=0.0630, instrument="zero"),
            CurveNode(tenor_years=1.0, rate=0.0650, instrument="zero"),
            CurveNode(tenor_years=3.0, rate=0.0675, instrument="zero"),
            CurveNode(tenor_years=5.0, rate=0.0695, instrument="zero"),
        ),
    )
    spread = basis_bps * 1e-4
    proj_spec = YieldCurveSpec(
        curve_id="MIBOR_PROJ",
        as_of_date=val_date,
        interpolation=CurveInterpolation.LOG_LINEAR_DF,
        nodes=tuple(
            CurveNode(tenor_years=n.tenor_years, rate=n.rate + spread, instrument="zero")
            for n in ois_spec.nodes
        ),
    )
    return ois_spec, proj_spec


def test_par_floater_theorem_single_vs_dual_curve() -> None:
    # Reset date: uncapped zero-spread FRN with projection == discount MUST price to exact 100.0
    reset_date = date(2026, 12, 15)
    ois_spec, _ = _make_dual_curves(reset_date, basis_bps=0.0)
    ois_curve = bootstrap_curve(ois_spec)
    frn = BondTermSheet(
        bond_id="PAR-FLOATER",
        issue_date=date(2025, 12, 15),
        maturity_date=date(2029, 12, 15),
        coupon_rate=0.065,
        frequency=4,
        day_count=DayCountConvention.ACT_365_FIXED,
        business_day_convention=BusinessDayConvention.UNADJUSTED,
        calendar=CalendarName.WEEKEND_ONLY,
        settlement_lag_days=0,
        floating_terms=FloatingRateTerms(spread_bps=0.0),
    )

    single_engine = BondPricingEngine(ois_curve, reset_date, projection_curve=ois_curve)
    res_single = single_engine.price_single(frn)
    assert res_single.dirty_price == pytest.approx(100.0, abs=1e-7)

    # With +35 bps MIBOR-OIS basis (projection > discount), FRN pays higher forward coupons
    # discounted at lower OIS rates => dirty price strictly > 100.0
    _, proj_spec = _make_dual_curves(reset_date, basis_bps=35.0)
    dual_engine = BondPricingEngine(ois_curve, reset_date, projection_curve=bootstrap_curve(proj_spec))
    res_dual = dual_engine.price_single(frn)
    assert res_dual.dirty_price > 100.80


def test_frn_reset_duration_cancellation() -> None:
    val_date = date(2026, 12, 4)
    ois_spec, proj_spec = _make_dual_curves(val_date, basis_bps=32.0)
    engine = BondPricingEngine(
        bootstrap_curve(ois_spec),
        val_date,
        projection_curve=bootstrap_curve(proj_spec),
    )
    frn = BondTermSheet(
        bond_id="FRN-BASIS-RISK",
        issue_date=date(2025, 9, 15),
        maturity_date=date(2030, 9, 15),
        coupon_rate=0.07,
        frequency=4,
        day_count=DayCountConvention.ACT_365_FIXED,
        floating_terms=FloatingRateTerms(
            spread_bps=75.0,
            floor_rate=0.04,
            cap_rate=0.12,
            last_fixing_rate=0.066,
        ),
    )
    basis = engine.analyze_dual_curve_frn_basis(frn)
    # Discount DV01 > 0, Projection DV01 < 0, and net parallel DV01 cancels nearly to next reset
    assert basis["discount_dv01_per_100"] > 0.025
    assert basis["projection_dv01_per_100"] < -0.020
    assert abs(basis["net_parallel_dv01_per_100"]) < 0.25 * abs(basis["discount_dv01_per_100"])
    assert 0.0 < basis["effective_reset_duration"] < 0.50


def test_workbench_scenario_endpoint_bullet_callable_and_frn() -> None:
    client = TestClient(web_app)
    val_date = date(2026, 12, 4)
    ois_spec, proj_spec = _make_dual_curves(val_date, basis_bps=30.0)

    # 1. Callable bond under -150 bps rally exhibits negative effective convexity
    callable_payload = {
        "valuation_date": "2026-12-04",
        "curve": ois_spec.model_dump(mode="json"),
        "bond": BondTermSheet(
            bond_id="SCEN-CALL",
            issue_date=date(2024, 6, 20),
            maturity_date=date(2032, 6, 20),
            coupon_rate=0.088,
            frequency=2,
            day_count=DayCountConvention.ACT_ACT_SEBI,
            call_schedule=(OptionScheduleEntry(effective_date=date(2028, 6, 20), strike_clean_price=100.0),),
        ).model_dump(mode="json"),
        "parallel_shift_bps": -150.0,
        "twist_2s10s_bps": 40.0,
        "rfq_inventory_units": 20.0,
    }
    resp_call = client.post("/api/v1/scenario", json=callable_payload)
    assert resp_call.status_code == 200
    data_call = resp_call.json()
    assert data_call["shocked"]["effective_convexity"] < 0.0
    assert len(data_call["price_yield_curve"]) == 21
    assert len(data_call["rfq"]["sweep"]) == 25

    # 2. Dual-curve FRN scenario returns dual_curve_frn decomposition
    frn_payload = {
        "valuation_date": "2026-12-04",
        "curve": ois_spec.model_dump(mode="json"),
        "projection_curve": proj_spec.model_dump(mode="json"),
        "bond": BondTermSheet(
            bond_id="SCEN-FRN",
            issue_date=date(2025, 9, 15),
            maturity_date=date(2029, 9, 15),
            coupon_rate=0.07,
            frequency=4,
            day_count=DayCountConvention.ACT_365_FIXED,
            floating_terms=FloatingRateTerms(spread_bps=90.0, last_fixing_rate=0.066),
        ).model_dump(mode="json"),
        "parallel_shift_bps": 50.0,
        "twist_2s10s_bps": -25.0,
    }
    resp_frn = client.post("/api/v1/scenario", json=frn_payload)
    assert resp_frn.status_code == 200
    data_frn = resp_frn.json()
    assert data_frn["dual_curve_frn"] is not None
    assert data_frn["dual_curve_frn"]["basis_dv01_per_100"] > 0.0
