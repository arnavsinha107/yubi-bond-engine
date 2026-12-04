from datetime import date

import numpy as np
import pytest

from bond_engine.curves.term_structure import bootstrap_curve
from bond_engine.domain.models import (
    BondTermSheet,
    CurveNode,
    InvestorBid,
    OrderBookSpec,
    RfqQuoteRequest,
    YieldCurveSpec,
)
from bond_engine.elasticity.demand import (
    analyze_rate_elasticity,
    solve_primary_order_book_elasticity,
    solve_rfq_optimal_quote,
)
from bond_engine.pricing.engine import BondPricingEngine


def test_analytical_rate_elasticity_identity_and_convexity_bound() -> None:
    val_date = date(2026, 12, 4)
    curve = bootstrap_curve(
        YieldCurveSpec(
            curve_id="ELAST",
            as_of_date=val_date,
            nodes=(
                CurveNode(tenor_years=1.0, rate=0.07, instrument="zero"),
                CurveNode(tenor_years=10.0, rate=0.07, instrument="zero"),
            ),
        )
    )
    engine = BondPricingEngine(curve, val_date)
    bond = BondTermSheet(
        bond_id="ELAST-BOND",
        issue_date=date(2024, 6, 15),
        maturity_date=date(2031, 6, 15),
        coupon_rate=0.075,
        frequency=2,
    )
    res = engine.price_single(bond)
    sched = engine.build_schedule(bond)

    # Exact identity: d ln(P) / d ln(1 + y/f) = -Macaulay Duration
    assert res.rate_elasticity_factor == pytest.approx(-res.macaulay_duration, abs=1e-12)

    shocks = analyze_rate_elasticity(
        res,
        np.array([c.time_years for c in sched.cash_flows]),
        np.array([c.comp_periods for c in sched.cash_flows]),
        np.array([c.total_amount for c in sched.cash_flows]),
        freq=2,
        shocks_bps=(-1.0, 1.0, -100.0, 100.0),
    )
    # Small 1bp arc elasticity converges closely to -Macaulay Duration
    assert shocks[0].arc_rate_elasticity == pytest.approx(-res.macaulay_duration, abs=0.02)
    # Convexity strictly dominates first-order duration tangent for large +/- 100 bps shocks
    for s in shocks:
        dy = s.shock_bps * 1e-4
        first_order_tangent = res.dirty_price * (1.0 - res.modified_duration * dy)
        assert s.repriced_dirty > first_order_tangent - 1e-10


def test_order_book_ped_and_rfq_optimal_quoting() -> None:
    book = OrderBookSpec(
        bond_id="TEST-AUCTION",
        issue_size=300.0,
        bids=(
            InvestorBid(bidder_id="B1", bid_price=101.0, quantity=120.0),
            InvestorBid(bidder_id="B2", bid_price=100.5, quantity=120.0),
            InvestorBid(bidder_id="B3", bid_price=100.0, quantity=120.0),
            InvestorBid(bidder_id="B4", bid_price=99.5, quantity=120.0),
        ),
    )
    auction = solve_primary_order_book_elasticity(book, bond_modified_duration=4.2, bond_ytm=0.075)
    assert auction.clearing_price == 100.0
    assert auction.bid_to_cover == pytest.approx(480.0 / 300.0)
    assert auction.point_ped_at_clearing < 0.0
    # Cross-yield elasticity: negative PED * negative rate elasticity > 0
    # (Higher yield => lower price => higher quantity demanded)
    assert auction.yield_cross_elasticity > 0.0

    # RFQ: positive inventory should push BUY ask quote DOWN compared to zero inventory
    req_flat = RfqQuoteRequest(
        bond_id="RFQ1", side="BUY", mid_price=100.0, trade_size=20.0, adv_liquidity=100.0, inventory_units=0.0
    )
    req_long = req_flat.model_copy(update={"inventory_units": 50.0})
    q_flat = solve_rfq_optimal_quote(req_flat)
    q_long = solve_rfq_optimal_quote(req_long)

    assert q_long.optimal_quote_price < q_flat.optimal_quote_price
    assert 0.0 < q_flat.win_probability < 1.0
    # Slippage monotonically increases with block size
    slips = [s[1] for s in q_flat.slippage_by_size]
    assert all(slips[i] < slips[i + 1] for i in range(len(slips) - 1))
