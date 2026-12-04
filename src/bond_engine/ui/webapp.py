from __future__ import annotations

import json
import math
from datetime import date
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

from bond_engine.curves.term_structure import bootstrap_curve, shift_curve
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
    projection_curve: YieldCurveSpec | None = None
    bond: BondTermSheet


class ScenarioRequest(BaseModel):
    valuation_date: date
    curve: YieldCurveSpec
    projection_curve: YieldCurveSpec | None = None
    bond: BondTermSheet
    parallel_shift_bps: float = Field(default=0.0, ge=-500.0, le=500.0)
    twist_2s10s_bps: float = Field(default=0.0, ge=-300.0, le=300.0)
    rfq_inventory_units: float = Field(default=0.0, ge=-500.0, le=500.0)
    rfq_trade_size: float = Field(default=25.0, gt=0.0)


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
            CurveNode(tenor_years=0.25, rate=0.0642, instrument="deposit"),
            CurveNode(tenor_years=0.50, rate=0.0655, instrument="deposit"),
            CurveNode(tenor_years=1.0, rate=0.0668, instrument="par_bond", frequency=2),
            CurveNode(tenor_years=2.0, rate=0.0679, instrument="par_bond", frequency=2),
            CurveNode(tenor_years=3.0, rate=0.0688, instrument="par_bond", frequency=2),
            CurveNode(tenor_years=5.0, rate=0.0702, instrument="par_bond", frequency=2),
            CurveNode(tenor_years=7.0, rate=0.0714, instrument="par_bond", frequency=2),
            CurveNode(tenor_years=10.0, rate=0.0724, instrument="par_bond", frequency=2),
            CurveNode(tenor_years=15.0, rate=0.0736, instrument="par_bond", frequency=2),
            CurveNode(tenor_years=30.0, rate=0.0744, instrument="par_bond", frequency=2),
        ),
    )


def _default_ois_curve() -> YieldCurveSpec:
    return YieldCurveSpec(
        curve_id="INR_MIBOR_OIS_DISCOUNT",
        as_of_date=date(2026, 12, 4),
        currency="INR",
        interpolation=CurveInterpolation.LOG_LINEAR_DF,
        nodes=(
            CurveNode(tenor_years=0.25, rate=0.0630, instrument="deposit"),
            CurveNode(tenor_years=0.50, rate=0.0638, instrument="deposit"),
            CurveNode(tenor_years=1.0, rate=0.0646, instrument="par_bond", frequency=2),
            CurveNode(tenor_years=3.0, rate=0.0663, instrument="par_bond", frequency=2),
            CurveNode(tenor_years=5.0, rate=0.0676, instrument="par_bond", frequency=2),
            CurveNode(tenor_years=10.0, rate=0.0694, instrument="par_bond", frequency=2),
        ),
    )


def _default_mibor_proj_curve() -> YieldCurveSpec:
    return YieldCurveSpec(
        curve_id="INR_TERM_MIBOR_PROJ",
        as_of_date=date(2026, 12, 4),
        currency="INR",
        interpolation=CurveInterpolation.LOG_LINEAR_DF,
        nodes=(
            CurveNode(tenor_years=0.25, rate=0.0658, instrument="deposit"),
            CurveNode(tenor_years=0.50, rate=0.0668, instrument="deposit"),
            CurveNode(tenor_years=1.0, rate=0.0679, instrument="par_bond", frequency=4),
            CurveNode(tenor_years=3.0, rate=0.0700, instrument="par_bond", frequency=4),
            CurveNode(tenor_years=5.0, rate=0.0715, instrument="par_bond", frequency=4),
            CurveNode(tenor_years=10.0, rate=0.0736, instrument="par_bond", frequency=4),
        ),
    )


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok", "engine": "yubi-bond-engine"}


@app.post("/api/v1/price")
def api_price_bond(req: PriceRequest) -> dict[str, Any]:
    try:
        curve = bootstrap_curve(req.curve)
        proj = bootstrap_curve(req.projection_curve) if req.projection_curve else None
        engine = BondPricingEngine(curve, req.valuation_date, projection_curve=proj)
        res = engine.price_single(req.bond)
        return res.model_dump(mode="json")
    except (BondValidationError, ValueError) as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@app.post("/api/v1/scenario")
def api_scenario(req: ScenarioRequest) -> dict[str, Any]:
    try:
        base_curve = bootstrap_curve(req.curve)
        base_proj = bootstrap_curve(req.projection_curve) if req.projection_curve else None
        base_engine = BondPricingEngine(base_curve, req.valuation_date, projection_curve=base_proj)
        base_res = base_engine.price_single(req.bond)

        shocked_curve = shift_curve(
            base_curve,
            parallel_bps=req.parallel_shift_bps,
            twist_2s10s_bps=req.twist_2s10s_bps,
        )
        shocked_proj = (
            shift_curve(
                base_proj,
                parallel_bps=req.parallel_shift_bps,
                twist_2s10s_bps=req.twist_2s10s_bps,
            )
            if base_proj is not None
            else None
        )
        shocked_engine = BondPricingEngine(shocked_curve, req.valuation_date, projection_curve=shocked_proj)
        shocked_res = shocked_engine.price_single(req.bond)

        # P&L Taylor & KRD Attribution
        actual_dp = shocked_res.dirty_price - base_res.dirty_price
        dy = req.parallel_shift_bps * 1e-4
        dur_dp = -base_res.dirty_price * base_res.effective_duration * dy
        conv_dp = 0.5 * base_res.dirty_price * base_res.effective_convexity * (dy * dy)

        def _twist_shift(t: float) -> float:
            if req.twist_2s10s_bps == 0.0:
                return 0.0
            if t <= 2.0:
                return -0.5 * req.twist_2s10s_bps
            if t >= 10.0:
                return 0.5 * req.twist_2s10s_bps
            return (-0.5 + (t - 2.0) / 8.0) * req.twist_2s10s_bps

        krd_dp = sum(
            -base_res.dirty_price * krd_v * ((req.parallel_shift_bps + _twist_shift(tk)) * 1e-4)
            for tk, krd_v in zip(base_res.krd_tenors, base_res.krd_values, strict=True)
        )
        taylor_total = krd_dp + conv_dp if req.twist_2s10s_bps != 0.0 else dur_dp + conv_dp

        # 21-point Price-Yield Curve (-250 to +250 bps parallel shifts)
        sweep_shifts = list(range(-250, 275, 25))
        py_curve: list[dict[str, float]] = []
        for sbps in sweep_shifts:
            sc_c = shift_curve(base_curve, parallel_bps=float(sbps))
            sc_p = shift_curve(base_proj, parallel_bps=float(sbps)) if base_proj is not None else None
            sc_res = BondPricingEngine(sc_c, req.valuation_date, projection_curve=sc_p).price_single(req.bond)
            dy_s = sbps * 1e-4
            tan_clean = base_res.clean_price - base_res.dirty_price * base_res.effective_duration * dy_s
            py_curve.append(
                {
                    "shift_bps": float(sbps),
                    "repriced_clean": sc_res.clean_price,
                    "tangent_clean": tan_clean,
                }
            )

        # Curve comparison points
        comp_tenors = (0.25, 0.5, 1.0, 2.0, 3.0, 5.0, 7.0, 10.0, 15.0, 30.0)
        curve_comp = [
            {
                "tenor": t,
                "base_zero_pct": base_curve.zero_rate(t) * 100.0,
                "shocked_zero_pct": shocked_curve.zero_rate(t) * 100.0,
                "proj_zero_pct": (shocked_proj.zero_rate(t) * 100.0 if shocked_proj else None),
            }
            for t in comp_tenors
        ]

        dual_frn = (
            shocked_engine.analyze_dual_curve_frn_basis(req.bond)
            if req.bond.floating_terms is not None
            else None
        )

        # RFQ Optimal Quoting & sweep curve anchored on shocked clean price
        mid_p = max(1.0, shocked_res.clean_price)
        rfq_req = RfqQuoteRequest(
            bond_id=req.bond.bond_id,
            side="BUY",
            mid_price=mid_p,
            trade_size=req.rfq_trade_size,
            adv_liquidity=120.0,
            num_dealers=5,
            inventory_units=req.rfq_inventory_units,
            risk_aversion_gamma=0.0006,
            sensitivity_k=3.4,
        )
        rfq_res = solve_rfq_optimal_quote(rfq_req)
        comp_factor = 1.0 + 0.25 * math.log1p(rfq_req.num_dealers)
        size_ratio = rfq_req.trade_size / rfq_req.adv_liquidity
        k_eff = rfq_req.sensitivity_k * comp_factor / (1.0 + 0.4 * math.sqrt(size_ratio))
        rfq_sweep = []
        for idx in range(25):
            q_p = mid_p - 0.6 + idx * (1.6 / 24.0)
            pw = 1.0 / (1.0 + math.exp(max(-40.0, min(40.0, k_eff * (q_p - mid_p)))))
            rfq_sweep.append(
                {
                    "quote_price": q_p,
                    "win_prob_pct": pw * 100.0,
                    "expected_edge": (q_p - rfq_res.reservation_price) * pw,
                }
            )

        return {
            "base": base_res.model_dump(mode="json"),
            "shocked": shocked_res.model_dump(mode="json"),
            "pnl_attribution": {
                "actual_dirty_change": actual_dp,
                "duration_approx_change": dur_dp,
                "convexity_approx_change": conv_dp,
                "krd_attributed_change": krd_dp,
                "unexplained_residual": actual_dp - taylor_total,
            },
            "price_yield_curve": py_curve,
            "curve_comparison": curve_comp,
            "dual_curve_frn": dual_frn,
            "rfq": {
                "mid_price": rfq_res.mid_price,
                "reservation_price": rfq_res.reservation_price,
                "optimal_quote_price": rfq_res.optimal_quote_price,
                "optimal_markup_bps": rfq_res.optimal_markup_bps,
                "win_probability_pct": rfq_res.win_probability * 100.0,
                "quote_elasticity_at_opt": rfq_res.quote_elasticity_at_opt,
                "expected_edge_per_unit": rfq_res.expected_edge_per_unit,
                "sweep": rfq_sweep,
            },
        }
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
    presets = {
        "sebi_ncd": {
            "label": "SEBI AAA Corporate NCD (Leap-Year Rules)",
            "curve": _default_curve().model_dump(mode="json"),
            "projection_curve": None,
            "bond": {
                "bond_id": "SEBI-NCD-AAA-2029",
                "issuer": "HDFC Credila Financial Services",
                "issue_date": "2023-10-15",
                "maturity_date": "2029-10-15",
                "coupon_rate": 0.0835,
                "frequency": 2,
                "day_count": "ACT/ACT_SEBI",
                "business_day_convention": "SEBI_NCD",
                "calendar": "INDIA_RBI",
                "credit_spread_bps": 65.0,
            },
        },
        "goi_30y": {
            "label": "GOI 30Y Long Sovereign Bond",
            "curve": _default_curve().model_dump(mode="json"),
            "projection_curve": None,
            "bond": {
                "bond_id": "IN-GSEC-736-2052",
                "issuer": "Government of India",
                "issue_date": "2022-08-20",
                "maturity_date": "2052-08-20",
                "coupon_rate": 0.0736,
                "frequency": 2,
                "day_count": "30E/360",
                "business_day_convention": "SEBI_NCD",
                "calendar": "INDIA_RBI",
                "credit_spread_bps": 0.0,
            },
        },
        "callable_tier2": {
            "label": "Callable Step-Up Tier-2 (Negative Convexity)",
            "curve": _default_curve().model_dump(mode="json"),
            "projection_curve": None,
            "bond": {
                "bond_id": "CALL-STEPUP-TIER2-2032",
                "issuer": "IndusInd Tier-2 Capital",
                "issue_date": "2024-06-20",
                "maturity_date": "2032-06-20",
                "coupon_rate": 0.0860,
                "frequency": 2,
                "day_count": "ACT/ACT_SEBI",
                "business_day_convention": "SEBI_NCD",
                "calendar": "INDIA_RBI",
                "credit_spread_bps": 98.0,
                "option_vol_annual": 0.012,
                "step_coupons": [{"effective_date": "2028-06-20", "coupon_rate": 0.0935}],
                "call_schedule": [
                    {"effective_date": "2028-06-20", "strike_clean_price": 100.0},
                    {"effective_date": "2030-06-20", "strike_clean_price": 100.0},
                ],
            },
        },
        "dual_frn": {
            "label": "Dual-Curve OIS/MIBOR Floating-Rate Note",
            "curve": _default_ois_curve().model_dump(mode="json"),
            "projection_curve": _default_mibor_proj_curve().model_dump(mode="json"),
            "bond": {
                "bond_id": "FRN-OIS-MIBOR-2029",
                "issuer": "REC Limited Dual-Curve FRN",
                "issue_date": "2025-09-15",
                "maturity_date": "2029-09-15",
                "coupon_rate": 0.0725,
                "frequency": 4,
                "day_count": "ACT/365F",
                "business_day_convention": "MODIFIED_FOLLOWING",
                "calendar": "INDIA_RBI",
                "credit_spread_bps": 55.0,
                "floating_terms": {
                    "spread_bps": 115.0,
                    "floor_rate": 0.0500,
                    "cap_rate": 0.1100,
                    "last_fixing_rate": 0.0670,
                },
            },
        },
        "amort_ptc": {
            "label": "Amortizing Securitized PTC",
            "curve": _default_curve().model_dump(mode="json"),
            "projection_curve": None,
            "bond": {
                "bond_id": "PTC-AMORT-2028",
                "issuer": "Yubi Northern Arc PTC Trust",
                "issue_date": "2026-06-15",
                "maturity_date": "2028-06-15",
                "coupon_rate": 0.0940,
                "frequency": 2,
                "day_count": "ACT/365F",
                "business_day_convention": "SEBI_NCD",
                "calendar": "INDIA_RBI",
                "credit_spread_bps": 104.0,
                "amortization_schedule": [
                    {"payment_date": "2026-12-15", "principal_fraction": 0.25},
                    {"payment_date": "2027-06-15", "principal_fraction": 0.25},
                    {"payment_date": "2027-12-15", "principal_fraction": 0.25},
                    {"payment_date": "2028-06-15", "principal_fraction": 0.25},
                ],
            },
        },
    }
    presets_json = json.dumps(presets)
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<title>Yubi Quant Bond &amp; Dual-Curve Scenario Workbench</title>
<style>
  :root {{ --bg:#070d19; --card:#101827; --border:#1e293b; --accent:#38bdf8; --green:#22c55e; --amber:#f59e0b; --rose:#f43f5e; --muted:#94a3b8; }}
  * {{ box-sizing:border-box; }}
  body {{ font-family:-apple-system,BlinkMacSystemFont,"Inter",sans-serif; background:var(--bg); color:#e2e8f0; margin:0; padding:20px; }}
  .wrap {{ max-width:1320px; margin:0 auto; }}
  h1 {{ margin:0 0 4px 0; font-size:22px; }}
  .sub {{ color:var(--muted); font-size:13px; margin-bottom:16px; }}
  .controls {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(210px,1fr)); gap:12px; background:var(--card); border:1px solid var(--border); border-radius:10px; padding:14px; margin-bottom:16px; }}
  .ctrl label {{ display:flex; justify-content:space-between; font-size:12px; color:#cbd5e1; margin-bottom:4px; font-weight:600; }}
  select, input[type=range] {{ width:100%; background:#0f172a; color:#e2e8f0; border:1px solid #334155; border-radius:6px; padding:6px; }}
  .kpis {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(160px,1fr)); gap:10px; margin-bottom:16px; }}
  .kpi {{ background:var(--card); border:1px solid var(--border); border-radius:8px; padding:12px; }}
  .kpi .lbl {{ font-size:11px; color:var(--muted); text-transform:uppercase; }}
  .kpi .val {{ font-size:20px; font-weight:700; color:var(--accent); margin-top:4px; font-variant-numeric:tabular-nums; }}
  .charts {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(480px,1fr)); gap:14px; margin-bottom:16px; }}
  .card {{ background:var(--card); border:1px solid var(--border); border-radius:10px; padding:14px; }}
  .card h2 {{ margin:0 0 8px 0; font-size:14px; color:#f8fafc; }}
  .legend {{ font-size:11px; color:var(--muted); margin-bottom:6px; }}
  details {{ background:var(--card); border:1px solid var(--border); border-radius:8px; padding:10px 14px; }}
  textarea {{ width:100%; height:220px; background:#090f1d; color:#a5f3fc; border:1px solid #334155; border-radius:6px; padding:10px; font-family:monospace; font-size:12px; margin-top:8px; }}
  button {{ background:#0284c7; color:white; border:none; padding:8px 14px; border-radius:6px; cursor:pointer; font-weight:600; margin-top:8px; }}
  .pill {{ display:inline-block; padding:2px 8px; border-radius:999px; font-size:11px; background:#1e293b; color:#38bdf8; margin-left:6px; }}
</style>
</head>
<body>
<div class="wrap">
  <h1>Yubi Fixed-Income &amp; Dual-Curve Scenario Workbench <span class="pill">Rust Decimal + CSR + Ho-Lee OAS</span></h1>
  <div class="sub">Interactive live defense console — switch instruments, shift/twist curves, inspect negative convexity, OIS/MIBOR FRN basis risk &amp; RFQ optimal quoting.</div>

  <div class="controls">
    <div class="ctrl">
      <label>Instrument Preset</label>
      <select id="preset" onchange="loadPreset()"></select>
    </div>
    <div class="ctrl">
      <label>Day-Count Basis</label>
      <select id="daycount" onchange="runScenario()">
        <option value="ACT/ACT_SEBI">ACT/ACT_SEBI (India NCD)</option>
        <option value="ACT/ACT_ISDA">ACT/ACT_ISDA</option>
        <option value="ACT/ACT_ICMA">ACT/ACT_ICMA</option>
        <option value="30E/360">30E/360 (India G-Sec)</option>
        <option value="ACT/365F">ACT/365F</option>
        <option value="ACT/360">ACT/360</option>
        <option value="30/360_US">30/360_US</option>
      </select>
    </div>
    <div class="ctrl">
      <label><span>Parallel Shift</span><span id="lbl-par">0 bps</span></label>
      <input id="sl-par" type="range" min="-250" max="250" step="10" value="0" oninput="onSlider()"/>
    </div>
    <div class="ctrl">
      <label><span>2s10s Twist</span><span id="lbl-twist">0 bps</span></label>
      <input id="sl-twist" type="range" min="-150" max="150" step="10" value="0" oninput="onSlider()"/>
    </div>
    <div class="ctrl">
      <label><span>Option Vol</span><span id="lbl-vol">120 bps</span></label>
      <input id="sl-vol" type="range" min="0" max="300" step="10" value="120" oninput="onSlider()"/>
    </div>
    <div class="ctrl">
      <label><span>RFQ Inventory</span><span id="lbl-inv">0 units</span></label>
      <input id="sl-inv" type="range" min="-80" max="80" step="5" value="0" oninput="onSlider()"/>
    </div>
  </div>

  <div class="kpis" id="kpis"></div>

  <div class="card" style="margin-bottom:14px;" id="pnl-bar"></div>

  <div class="charts">
    <div class="card">
      <h2>1. Price-Yield Convexity vs Duration Tangent</h2>
      <div class="legend"><span style="color:#38bdf8">&#9644; Actual Repriced Clean</span> &nbsp; <span style="color:#f59e0b">- - Linear Duration Tangent</span></div>
      <div id="chart-py"></div>
    </div>
    <div class="card">
      <h2>2. Discount / Shocked / Projection Zero Curves (%)</h2>
      <div class="legend"><span style="color:#38bdf8">&#9644; Base Curve</span> &nbsp; <span style="color:#f43f5e">&#9644; Shocked Curve</span> &nbsp; <span style="color:#22c55e">- - Proj Curve (FRN)</span></div>
      <div id="chart-curve"></div>
    </div>
    <div class="card">
      <h2>3. Key-Rate Duration Profile (9 Tenors)</h2>
      <div class="legend">Localized 1bp tent shocks across [0.25Y .. 30Y]</div>
      <div id="chart-krd"></div>
    </div>
    <div class="card">
      <h2>4. RFQ Optimal Quote Edge &amp; Win Probability</h2>
      <div class="legend"><span style="color:#22c55e">&#9644; Expected Edge</span> &nbsp; <span style="color:#38bdf8">- - Hit Rate P_win (%)</span></div>
      <div id="chart-rfq"></div>
    </div>
  </div>

  <details>
    <summary style="cursor:pointer;font-weight:600;font-size:13px;">Raw Term Sheet &amp; Curve JSON (Advanced Live Edit)</summary>
    <textarea id="raw-json"></textarea>
    <button onclick="runFromRaw()">Run From Raw JSON</button>
  </details>
</div>

<script>
const PRESETS = {presets_json};
let currentState = null;

function initPresets() {{
  const sel = document.getElementById('preset');
  for (const [k, v] of Object.entries(PRESETS)) {{
    const opt = document.createElement('option');
    opt.value = k;
    opt.textContent = v.label;
    sel.appendChild(opt);
  }}
  sel.value = 'callable_tier2';
  loadPreset();
}}

function loadPreset() {{
  const p = PRESETS[document.getElementById('preset').value];
  currentState = JSON.parse(JSON.stringify(p));
  document.getElementById('daycount').value = currentState.bond.day_count;
  const volBps = Math.round((currentState.bond.option_vol_annual ?? 0.012) * 10000);
  document.getElementById('sl-vol').value = volBps;
  document.getElementById('lbl-vol').textContent = volBps + ' bps';
  document.getElementById('raw-json').value = JSON.stringify({{
    valuation_date: '2026-12-04',
    curve: currentState.curve,
    projection_curve: currentState.projection_curve,
    bond: currentState.bond
  }}, null, 2);
  runScenario();
}}

let debounceTimer = null;
function onSlider() {{
  document.getElementById('lbl-par').textContent = document.getElementById('sl-par').value + ' bps';
  document.getElementById('lbl-twist').textContent = document.getElementById('sl-twist').value + ' bps';
  document.getElementById('lbl-vol').textContent = document.getElementById('sl-vol').value + ' bps';
  document.getElementById('lbl-inv').textContent = document.getElementById('sl-inv').value + ' units';
  clearTimeout(debounceTimer);
  debounceTimer = setTimeout(runScenario, 80);
}}

async function runScenario() {{
  if (!currentState) return;
  currentState.bond.day_count = document.getElementById('daycount').value;
  currentState.bond.option_vol_annual = Number(document.getElementById('sl-vol').value) / 10000.0;
  const payload = {{
    valuation_date: '2026-12-04',
    curve: currentState.curve,
    projection_curve: currentState.projection_curve,
    bond: currentState.bond,
    parallel_shift_bps: Number(document.getElementById('sl-par').value),
    twist_2s10s_bps: Number(document.getElementById('sl-twist').value),
    rfq_inventory_units: Number(document.getElementById('sl-inv').value),
    rfq_trade_size: 25.0
  }};
  document.getElementById('raw-json').value = JSON.stringify({{
    valuation_date: payload.valuation_date,
    curve: payload.curve,
    projection_curve: payload.projection_curve,
    bond: payload.bond
  }}, null, 2);
  const res = await fetch('/api/v1/scenario', {{
    method: 'POST',
    headers: {{'Content-Type': 'application/json'}},
    body: JSON.stringify(payload)
  }});
  const data = await res.json();
  if (!res.ok) {{
    document.getElementById('pnl-bar').textContent = 'Error: ' + JSON.stringify(data);
    return;
  }}
  renderAll(data);
}}

async function runFromRaw() {{
  const parsed = JSON.parse(document.getElementById('raw-json').value);
  currentState.curve = parsed.curve;
  currentState.projection_curve = parsed.projection_curve ?? null;
  currentState.bond = parsed.bond;
  runScenario();
}}

function renderLineSvg(seriesList, xVals, yLabel) {{
  const w = 520, h = 210, pl = 52, pr = 16, pt = 14, pb = 28;
  const allY = seriesList.flatMap(s => s.vals.filter(v => v !== null));
  const minX = Math.min(...xVals), maxX = Math.max(...xVals);
  const minY = Math.min(...allY), maxY = Math.max(...allY);
  const dx = Math.max(maxX - minX, 1e-9), dy = Math.max(maxY - minY, 1e-9);
  const sx = x => pl + ((x - minX) / dx) * (w - pl - pr);
  const sy = y => pt + (1 - (y - minY) / dy) * (h - pt - pb);
  let paths = '';
  for (const s of seriesList) {{
    const pts = [];
    for (let i = 0; i < xVals.length; i++) {{
      if (s.vals[i] !== null) pts.push(`${{sx(xVals[i]).toFixed(1)}},${{sy(s.vals[i]).toFixed(1)}}`);
    }}
    const dash = s.dash ? ' stroke-dasharray="5,4"' : '';
    paths += `<polyline fill="none" stroke="${{s.color}}" stroke-width="2.3"${{dash}} points="${{pts.join(' ')}}"/>`;
  }}
  return `<svg viewBox="0 0 ${{w}} ${{h}}" width="100%" height="${{h}}">
    <line x1="${{pl}}" y1="${{pt}}" x2="${{pl}}" y2="${{h-pb}}" stroke="#334155"/>
    <line x1="${{pl}}" y1="${{h-pb}}" x2="${{w-pr}}" y2="${{h-pb}}" stroke="#334155"/>
    ${{paths}}
    <text x="${{pl-6}}" y="${{pt+10}}" fill="#94a3b8" font-size="10" text-anchor="end">${{maxY.toFixed(2)}}</text>
    <text x="${{pl-6}}" y="${{h-pb}}" fill="#94a3b8" font-size="10" text-anchor="end">${{minY.toFixed(2)}}</text>
    <text x="${{pl}}" y="${{h-8}}" fill="#94a3b8" font-size="10">${{minX}}</text>
    <text x="${{w-pr}}" y="${{h-8}}" fill="#94a3b8" font-size="10" text-anchor="end">${{maxX}} (${{yLabel}})</text>
  </svg>`;
}}

function renderBarSvg(labels, vals) {{
  const w = 520, h = 210, pl = 42, pr = 14, pt = 16, pb = 28;
  const maxV = Math.max(...vals.map(Math.abs), 1e-4);
  const pw = w - pl - pr, ph = h - pt - pb;
  const step = pw / vals.length, bw = Math.max(10, step * 0.62);
  let bars = '';
  vals.forEach((v, i) => {{
    const bh = (Math.abs(v) / maxV) * ph;
    const x = pl + i * step + (step - bw) / 2;
    const y = pt + ph - bh;
    bars += `<rect x="${{x.toFixed(1)}}" y="${{y.toFixed(1)}}" width="${{bw.toFixed(1)}}" height="${{bh.toFixed(1)}}" rx="3" fill="${{v >= 0 ? '#22c55e' : '#f43f5e'}}"/>`;
    bars += `<text x="${{(x + bw/2).toFixed(1)}}" y="${{h-8}}" fill="#94a3b8" font-size="10" text-anchor="middle">${{labels[i]}}Y</text>`;
    bars += `<text x="${{(x + bw/2).toFixed(1)}}" y="${{Math.max(pt+9, y-3).toFixed(1)}}" fill="#e2e8f0" font-size="9" text-anchor="middle">${{v.toFixed(2)}}</text>`;
  }});
  return `<svg viewBox="0 0 ${{w}} ${{h}}" width="100%" height="${{h}}"><line x1="${{pl}}" y1="${{pt+ph}}" x2="${{w-pr}}" y2="${{pt+ph}}" stroke="#334155"/>${{bars}}</svg>`;
}}

function renderAll(d) {{
  const s = d.shocked, b = d.base, pnl = d.pnl_attribution, rfq = d.rfq;
  const kpiItems = [
    ['Clean Price', s.clean_price.toFixed(4)],
    ['Dirty / Accrued', `${{s.dirty_price.toFixed(4)}} / ${{s.accrued_interest.toFixed(3)}}`],
    ['YTM / YTW', `${{(s.ytm*100).toFixed(3)}}% / ${{(s.ytw*100).toFixed(3)}}%`],
    ['Eff Dur / Cvx', `${{s.effective_duration.toFixed(3)}} / ${{s.effective_convexity.toFixed(2)}}`],
    ['OAS / Option Val', `${{s.oas_bps.toFixed(1)}} bps / ${{s.embedded_option_value.toFixed(3)}}`],
    ['RFQ Opt Quote', `${{rfq.optimal_quote_price.toFixed(4)}} (${{rfq.win_probability_pct.toFixed(1)}}%)`],
    ['|Dec - f64| Drift', s.audit_parity_abs_diff.toExponential(2)]
  ];
  document.getElementById('kpis').innerHTML = kpiItems.map(([l, v]) =>
    `<div class="kpi"><div class="lbl">${{l}}</div><div class="val">${{v}}</div></div>`
  ).join('');

  let dualHtml = '';
  if (d.dual_curve_frn) {{
    const f = d.dual_curve_frn;
    dualHtml = ` | <strong>Dual-Curve FRN:</strong> DiscDV01=${{f.discount_dv01_per_100.toFixed(4)}}, ProjDV01=${{f.projection_dv01_per_100.toFixed(4)}}, NetDV01=${{f.net_parallel_dv01_per_100.toFixed(4)}} (ResetDur=${{f.effective_reset_duration.toFixed(3)}}Y)`;
  }}
  document.getElementById('pnl-bar').innerHTML =
    `<strong>Scenario P&amp;L Attribution:</strong> Actual &Delta;P = <code>${{pnl.actual_dirty_change.toFixed(4)}}</code> | Duration/KRD = <code>${{(pnl.krd_attributed_change).toFixed(4)}}</code> | Convexity = <code>${{pnl.convexity_approx_change.toFixed(4)}}</code> | Residual = <code>${{pnl.unexplained_residual.toFixed(4)}}</code>${{dualHtml}}`;

  document.getElementById('chart-py').innerHTML = renderLineSvg(
    [
      {{ color:'#38bdf8', vals:d.price_yield_curve.map(p => p.repriced_clean), dash:false }},
      {{ color:'#f59e0b', vals:d.price_yield_curve.map(p => p.tangent_clean), dash:true }}
    ],
    d.price_yield_curve.map(p => p.shift_bps),
    'bps'
  );
  document.getElementById('chart-curve').innerHTML = renderLineSvg(
    [
      {{ color:'#38bdf8', vals:d.curve_comparison.map(p => p.base_zero_pct), dash:false }},
      {{ color:'#f43f5e', vals:d.curve_comparison.map(p => p.shocked_zero_pct), dash:false }},
      {{ color:'#22c55e', vals:d.curve_comparison.map(p => p.proj_zero_pct), dash:true }}
    ],
    d.curve_comparison.map(p => p.tenor),
    'Y'
  );
  document.getElementById('chart-krd').innerHTML = renderBarSvg(
    s.krd_tenors.map(t => String(t)),
    s.krd_values
  );
  const maxEdge = Math.max(...rfq.sweep.map(x => Math.abs(x.expected_edge)), 1e-4);
  document.getElementById('chart-rfq').innerHTML = renderLineSvg(
    [
      {{ color:'#22c55e', vals:rfq.sweep.map(x => (x.expected_edge / maxEdge) * 100.0), dash:false }},
      {{ color:'#38bdf8', vals:rfq.sweep.map(x => x.win_prob_pct), dash:true }}
    ],
    rfq.sweep.map(x => Number(x.quote_price.toFixed(2))),
    `P*=${{rfq.optimal_quote_price.toFixed(3)}}`
  );
}}

initPresets();
</script>
</body>
</html>
"""
