from __future__ import annotations

from datetime import date
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

from bond_engine.curves.term_structure import bootstrap_curve
from bond_engine.domain.models import (
    BondTermSheet,
    BondValidationError,
    CurveInterpolation,
    CurveNode,
    OrderBookSpec,
    RfqQuoteRequest,
    YieldCurveSpec,
)
from bond_engine.elasticity.demand import (
    solve_primary_order_book_elasticity,
    solve_rfq_optimal_quote,
)
from bond_engine.pricing.engine import BondPricingEngine

app = FastAPI(
    title="Yubi High-Precision Bond Pricing & Elasticity API",
    version="1.0.0",
)


class PriceRequest(BaseModel):
    valuation_date: date
    curve: YieldCurveSpec
    bond: BondTermSheet


class AuctionRequest(BaseModel):
    order_book: OrderBookSpec
    modified_duration: float = Field(default=4.5, gt=0.0)
    ytm: float = Field(default=0.075, ge=-0.05, le=1.0)


def _default_curve() -> YieldCurveSpec:
    return YieldCurveSpec(
        curve_id="INR_FBIL_LIVE",
        as_of_date=date(2026, 12, 4),
        currency="INR",
        interpolation=CurveInterpolation.LOG_LINEAR_DF,
        nodes=(
            CurveNode(tenor_years=0.25, rate=0.0645, instrument="deposit"),
            CurveNode(tenor_years=0.50, rate=0.0658, instrument="deposit"),
            CurveNode(tenor_years=1.0, rate=0.0672, instrument="par_bond", frequency=2),
            CurveNode(tenor_years=3.0, rate=0.0695, instrument="par_bond", frequency=2),
            CurveNode(tenor_years=5.0, rate=0.0712, instrument="par_bond", frequency=2),
            CurveNode(tenor_years=10.0, rate=0.0728, instrument="par_bond", frequency=2),
        ),
    )


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok", "engine": "yubi-bond-engine"}


@app.post("/api/v1/price")
def api_price_bond(req: PriceRequest) -> dict[str, Any]:
    try:
        curve = bootstrap_curve(req.curve)
        engine = BondPricingEngine(curve, req.valuation_date)
        res = engine.price_single(req.bond)
        return res.model_dump(mode="json")
    except (BondValidationError, ValueError) as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@app.post("/api/v1/elasticity/rfq")
def api_rfq_quote(req: RfqQuoteRequest) -> dict[str, Any]:
    res = solve_rfq_optimal_quote(req)
    return {
        "bond_id": res.bond_id,
        "side": res.side,
        "mid_price": res.mid_price,
        "reservation_price": res.reservation_price,
        "optimal_quote_price": res.optimal_quote_price,
        "optimal_markup_bps": res.optimal_markup_bps,
        "win_probability": res.win_probability,
        "quote_elasticity_at_opt": res.quote_elasticity_at_opt,
        "expected_edge_per_unit": res.expected_edge_per_unit,
    }


@app.post("/api/v1/elasticity/auction")
def api_auction(req: AuctionRequest) -> dict[str, Any]:
    res = solve_primary_order_book_elasticity(req.order_book, req.modified_duration, req.ytm)
    return {
        "bond_id": res.bond_id,
        "clearing_price": res.clearing_price,
        "bid_to_cover": res.bid_to_cover,
        "point_ped_at_clearing": res.point_ped_at_clearing,
        "yield_cross_elasticity": res.yield_cross_elasticity,
        "revenue_maximizing_price": res.revenue_maximizing_price,
    }


@app.get("/", response_class=HTMLResponse)
def workbench_ui() -> str:
    default_curve_json = _default_curve().model_dump_json(indent=2)
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<title>Yubi Bond Engine Workbench</title>
<style>
  body {{ font-family: -apple-system, BlinkMacSystemFont, sans-serif; background:#0b1120; color:#e2e8f0; margin:0; padding:24px; }}
  .wrap {{ max-width:980px; margin:0 auto; }}
  textarea {{ width:100%; height:240px; background:#0f172a; color:#a5f3fc; border:1px solid #334155; border-radius:8px; padding:12px; font-family:monospace; font-size:12px; }}
  button {{ background:#0284c7; color:white; border:none; padding:10px 18px; border-radius:6px; cursor:pointer; font-weight:600; margin-top:10px; }}
  pre {{ background:#111827; border:1px solid #1e293b; border-radius:8px; padding:14px; font-size:12px; overflow:auto; }}
</style>
</head>
<body>
<div class="wrap">
  <h1>Yubi Bond Pricing &amp; RFQ Elasticity Live Workbench</h1>
  <p>Edit term-sheet / curve JSON below and price live via Rust Decimal + CSR Core:</p>
  <textarea id="payload">{{
  "valuation_date": "2026-12-04",
  "curve": {default_curve_json},
  "bond": {{
    "bond_id": "LIVE-SEBI-NCD-2031",
    "issuer": "Yubi Infra Finance Ltd",
    "issue_date": "2023-10-15",
    "maturity_date": "2031-10-15",
    "coupon_rate": 0.0825,
    "frequency": 2,
    "day_count": "ACT/ACT_SEBI",
    "business_day_convention": "SEBI_NCD",
    "calendar": "INDIA_RBI",
    "credit_spread_bps": 75.0
  }}
}}</textarea>
  <button onclick="runPrice()">Run Exact + CSR Pricing</button>
  <pre id="out">Click "Run Exact + CSR Pricing" to evaluate...</pre>
</div>
<script>
async function runPrice() {{
  const out = document.getElementById('out');
  out.textContent = 'Computing...';
  try {{
    const body = JSON.parse(document.getElementById('payload').value);
    const res = await fetch('/api/v1/price', {{
      method: 'POST',
      headers: {{'Content-Type': 'application/json'}},
      body: JSON.stringify(body)
    }});
    const data = await res.json();
    out.textContent = JSON.stringify(data, null, 2);
  }} catch (e) {{
    out.textContent = 'Error: ' + e;
  }}
}}
</script>
</body>
</html>
"""
