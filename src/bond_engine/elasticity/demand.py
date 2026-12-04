from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize_scalar

from bond_engine.domain.models import BondAnalyticsResult, OrderBookSpec, RfqQuoteRequest


@dataclass(frozen=True)
class RateShockPoint:
    shock_bps: float
    repriced_dirty: float
    taylor_approx_dirty: float
    pct_change: float
    arc_rate_elasticity: float


@dataclass(frozen=True)
class AuctionClearingResult:
    bond_id: str
    issue_size: float
    clearing_price: float
    total_subscribed: float
    bid_to_cover: float
    point_ped_at_clearing: float
    yield_cross_elasticity: float
    revenue_maximizing_price: float
    max_proceeds: float
    demand_curve_points: tuple[tuple[float, float, float], ...]  # (price, cum_qty, ped)


@dataclass(frozen=True)
class RfqOptimalQuoteResult:
    bond_id: str
    side: str
    mid_price: float
    reservation_price: float
    optimal_quote_price: float
    optimal_markup_bps: float
    win_probability: float
    quote_elasticity_at_opt: float
    expected_edge_per_unit: float
    slippage_by_size: tuple[tuple[float, float], ...]  # (size_ratio_to_adv, impact_bps)


def analyze_rate_elasticity(
    analytics: BondAnalyticsResult,
    cf_times: np.ndarray,
    cf_comp_periods: np.ndarray,
    cf_amounts: np.ndarray,
    freq: int = 2,
    shocks_bps: tuple[float, ...] = (-200.0, -100.0, -50.0, 50.0, 100.0, 200.0),
) -> list[RateShockPoint]:
    """
    Evaluates analytical yield elasticity & exact Taylor convexity decomposition across rate shocks.
    Exact identity: d ln(P) / d ln(1 + y/f) = -Macaulay Duration.
    """
    p0 = analytics.dirty_price
    y0 = analytics.ytm
    f = max(freq, 1)
    results: list[RateShockPoint] = []

    for bps in shocks_bps:
        dy = bps * 1e-4
        y1 = max(-f + 1e-4, y0 + dy)
        base1 = 1.0 + y1 / f
        p1 = float(np.sum(cf_amounts * np.power(base1, -cf_comp_periods)))
        taylor = p0 * (1.0 - analytics.modified_duration * dy + 0.5 * analytics.convexity * dy * dy)
        pct_dp = (p1 - p0) / p0
        g0 = (1.0 + y0 / f) ** f
        g1 = (1.0 + y1 / f) ** f
        pct_d_gross = (g1 - g0) / g0
        arc_elast = pct_dp / pct_d_gross if abs(pct_d_gross) > 1e-12 else -analytics.macaulay_duration
        results.append(
            RateShockPoint(
                shock_bps=bps,
                repriced_dirty=p1,
                taylor_approx_dirty=taylor,
                pct_change=pct_dp,
                arc_rate_elasticity=arc_elast,
            )
        )
    return results


def solve_primary_order_book_elasticity(
    book: OrderBookSpec,
    bond_modified_duration: float,
    bond_ytm: float,
    *,
    bandwidth_price: float = 0.65,
) -> AuctionClearingResult:
    """
    Models institutional primary-issuance demand curve Q_d(P) from discrete bids via
    smooth monotonic kernel cumulative demand, solving uniform Dutch clearing price,
    point PED epsilon_d = (P/Q) dQ/dP, cross-yield elasticity, and revenue-max price.
    """
    sorted_bids = sorted(book.bids, key=lambda b: b.bid_price, reverse=True)
    prices_b = np.array([b.bid_price for b in sorted_bids], dtype=np.float64)
    qtys_b = np.array([b.quantity for b in sorted_bids], dtype=np.float64)

    # Exact discrete Dutch clearing price where cumulative demand >= issue_size
    cum_discrete = np.cumsum(qtys_b)
    idx_clear = int(np.searchsorted(cum_discrete, book.issue_size, side="left"))
    idx_clear = min(idx_clear, len(prices_b) - 1)
    discrete_clear_p = float(prices_b[idx_clear])

    # Smooth monotone logistic CDF demand representation for continuous derivative dQ/dP < 0
    scale = max(bandwidth_price, float(np.std(prices_b)) * 0.45, 0.20)

    def demand_q(p: float) -> float:
        z = np.clip((p - prices_b) / scale, -40.0, 40.0)
        # Survival function: fraction willing to buy at price p <= bid_price
        weights = 1.0 / (1.0 + np.exp(z))
        return float(np.sum(qtys_b * weights))

    def dq_dp(p: float) -> float:
        z = np.clip((p - prices_b) / scale, -40.0, 40.0)
        e_z = np.exp(z)
        deriv = -(e_z / ((1.0 + e_z) ** 2)) / scale
        return float(np.sum(qtys_b * deriv))

    def point_ped(p: float) -> float:
        q = demand_q(p)
        if q <= 1e-12:
            return -100.0
        return (p / q) * dq_dp(p)

    # Revenue-maximizing price: max_P [ P * min(Q_d(P), issue_size) ] or unconstrained P * Q_d(P)
    p_lo = float(np.min(prices_b)) - 1.5 * scale
    p_hi = float(np.max(prices_b)) + 0.5 * scale
    opt = minimize_scalar(
        lambda p: -(p * demand_q(p)),
        bounds=(max(1.0, p_lo), p_hi),
        method="bounded",
    )
    rev_max_p = float(opt.x)
    max_proc = float(-opt.fun)

    ped_clear = point_ped(discrete_clear_p)
    # Chain rule: d ln Q / d ln y = (d ln Q / d ln P) * (d ln P / d ln y)
    yield_elast = -bond_ytm * bond_modified_duration
    cross_yield_elast = ped_clear * yield_elast

    grid_p = np.linspace(max(1.0, float(np.min(prices_b)) - 0.5), float(np.max(prices_b)) + 0.5, 25)
    curve_pts = tuple((float(p), demand_q(float(p)), point_ped(float(p))) for p in grid_p)

    return AuctionClearingResult(
        bond_id=book.bond_id,
        issue_size=book.issue_size,
        clearing_price=discrete_clear_p,
        total_subscribed=float(cum_discrete[-1]),
        bid_to_cover=float(cum_discrete[-1] / book.issue_size),
        point_ped_at_clearing=ped_clear,
        yield_cross_elasticity=cross_yield_elast,
        revenue_maximizing_price=rev_max_p,
        max_proceeds=max_proc,
        demand_curve_points=curve_pts,
    )


def solve_rfq_optimal_quote(req: RfqQuoteRequest) -> RfqOptimalQuoteResult:
    """
    MarketAxess-style RFQ Optimal Dealer Quoting with Ho-Stoll / Avellaneda-Stoikov
    inventory reservation skew and size-dependent market impact.

    For BUY inquiry (client buys, dealer sells):
      P_res = mid - gamma * inventory_units * mid * 0.01  (long inventory => lower ask to offload)
      P_win(P) = 1 / (1 + exp(k_eff * (P - P_mid)))
    For SELL inquiry (client sells, dealer buys):
      P_res = mid - gamma * inventory_units * mid * 0.01
      P_win(P) = 1 / (1 + exp(k_eff * (P_mid - P)))
    """
    size_ratio = req.trade_size / req.adv_liquidity
    # Liquidity & competition amplify quote sensitivity k_eff; large block size creates concave impact
    comp_factor = 1.0 + 0.25 * math.log1p(req.num_dealers)
    k_eff = req.sensitivity_k * comp_factor / (1.0 + 0.4 * math.sqrt(size_ratio))

    # Ho-Stoll inventory reservation shift (positive inventory pushes ask & bid down)
    inv_skew = req.risk_aversion_gamma * req.inventory_units * (req.mid_price * 0.01)
    # Size impact penalty in price units
    size_penalty = 0.08 * math.sqrt(size_ratio)
    if req.side == "BUY":
        p_res = req.mid_price - inv_skew + size_penalty

        def win_prob(p: float) -> float:
            x = max(-40.0, min(40.0, k_eff * (p - req.mid_price)))
            return 1.0 / (1.0 + math.exp(x))

        def expected_pnl(p: float) -> float:
            return (p - p_res) * win_prob(p)

        bounds = (max(0.01, p_res - 0.5), req.mid_price + 6.0 / k_eff + 1.0)
    else:
        p_res = req.mid_price - inv_skew - size_penalty

        def win_prob(p: float) -> float:
            x = max(-40.0, min(40.0, k_eff * (req.mid_price - p)))
            return 1.0 / (1.0 + math.exp(x))

        def expected_pnl(p: float) -> float:
            return (p_res - p) * win_prob(p)

        bounds = (max(0.01, req.mid_price - 6.0 / k_eff - 1.0), p_res + 0.5)

    res = minimize_scalar(lambda p: -expected_pnl(p), bounds=bounds, method="bounded")
    p_star = float(res.x)
    pw_star = win_prob(p_star)

    # Numerical elasticity of hit rate wrt quote price: (P / P_win) * dP_win/dP
    eps = 1e-5
    dpw = (win_prob(p_star + eps) - win_prob(p_star - eps)) / (2.0 * eps)
    quote_elast = (p_star / max(pw_star, 1e-12)) * dpw

    markup_bps = (
        ((p_star - req.mid_price) / req.mid_price) * 10000.0
        if req.side == "BUY"
        else ((req.mid_price - p_star) / req.mid_price) * 10000.0
    )

    # Monotonic block-size slippage curve (in bps)
    slippage = tuple(
        (
            r,
            float((0.08 * math.sqrt(r) / req.mid_price) * 10000.0),
        )
        for r in (0.01, 0.05, 0.10, 0.25, 0.50, 1.00, 1.50)
    )

    return RfqOptimalQuoteResult(
        bond_id=req.bond_id,
        side=req.side,
        mid_price=req.mid_price,
        reservation_price=p_res,
        optimal_quote_price=p_star,
        optimal_markup_bps=markup_bps,
        win_probability=pw_star,
        quote_elasticity_at_opt=quote_elast,
        expected_edge_per_unit=float(-res.fun),
        slippage_by_size=slippage,
    )
