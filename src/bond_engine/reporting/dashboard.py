from __future__ import annotations

import html
import json
from pathlib import Path
from typing import Any


def _svg_line_chart(
    points: list[tuple[float, float]],
    *,
    width: int = 520,
    height: int = 220,
    stroke: str = "#38bdf8",
    x_label: str = "",
    y_label: str = "",
) -> str:
    if len(points) < 2:
        return "<svg></svg>"
    pad_l, pad_r, pad_t, pad_b = 54, 20, 18, 34
    xs = [p[0] for p in points]
    ys = [p[1] for p in points]
    min_x, max_x = min(xs), max(xs)
    min_y, max_y = min(ys), max(ys)
    dx = max(max_x - min_x, 1e-9)
    dy = max(max_y - min_y, 1e-9)
    plot_w = width - pad_l - pad_r
    plot_h = height - pad_t - pad_b

    def sx(x: float) -> float:
        return pad_l + ((x - min_x) / dx) * plot_w

    def sy(y: float) -> float:
        return pad_t + (1.0 - (y - min_y) / dy) * plot_h

    poly = " ".join(f"{sx(x):.1f},{sy(y):.1f}" for x, y in points)
    dots = "".join(f'<circle cx="{sx(x):.1f}" cy="{sy(y):.1f}" r="3" fill="{stroke}" />' for x, y in points)
    return (
        f'<svg viewBox="0 0 {width} {height}" width="100%" height="{height}">'
        f'<line x1="{pad_l}" y1="{pad_t}" x2="{pad_l}" y2="{height - pad_b}" stroke="#334155"/>'
        f'<line x1="{pad_l}" y1="{height - pad_b}" x2="{width - pad_r}" y2="{height - pad_b}" stroke="#334155"/>'
        f'<polyline fill="none" stroke="{stroke}" stroke-width="2.5" points="{poly}"/>'
        f"{dots}"
        f'<text x="{pad_l - 6}" y="{pad_t + 10}" fill="#94a3b8" font-size="10" text-anchor="end">{max_y:.2f}</text>'
        f'<text x="{pad_l - 6}" y="{height - pad_b}" fill="#94a3b8" font-size="10" text-anchor="end">{min_y:.2f}</text>'
        f'<text x="{pad_l}" y="{height - 10}" fill="#94a3b8" font-size="10">{min_x:.2f} {html.escape(x_label)}</text>'
        f'<text x="{width - pad_r}" y="{height - 10}" fill="#94a3b8" font-size="10" text-anchor="end">{max_x:.2f} {html.escape(x_label)}</text>'
        f'<text x="{pad_l + 6}" y="{pad_t + 10}" fill="#cbd5e1" font-size="10">{html.escape(y_label)}</text>'
        "</svg>"
    )


def _svg_bar_chart(
    labels: list[str],
    values: list[float],
    *,
    width: int = 520,
    height: int = 220,
    fill: str = "#22c55e",
) -> str:
    if not values:
        return "<svg></svg>"
    pad_l, pad_r, pad_t, pad_b = 46, 16, 18, 36
    max_v = max(max(abs(v) for v in values), 1e-6)
    plot_w = width - pad_l - pad_r
    plot_h = height - pad_t - pad_b
    n = len(values)
    bar_w = max(8.0, (plot_w / n) * 0.65)
    step = plot_w / n
    bars = []
    for i, (lbl, val) in enumerate(zip(labels, values, strict=True)):
        bh = (abs(val) / max_v) * plot_h
        x = pad_l + i * step + (step - bar_w) * 0.5
        y = pad_t + plot_h - bh
        bars.append(
            f'<rect x="{x:.1f}" y="{y:.1f}" width="{bar_w:.1f}" height="{bh:.1f}" rx="3" fill="{fill}"/>'
            f'<text x="{x + bar_w / 2:.1f}" y="{height - 12}" fill="#94a3b8" font-size="10" text-anchor="middle">{html.escape(lbl)}</text>'
            f'<text x="{x + bar_w / 2:.1f}" y="{max(pad_t + 10, y - 4):.1f}" fill="#e2e8f0" font-size="9" text-anchor="middle">{val:.2f}</text>'
        )
    return (
        f'<svg viewBox="0 0 {width} {height}" width="100%" height="{height}">'
        f'<line x1="{pad_l}" y1="{pad_t + plot_h}" x2="{width - pad_r}" y2="{pad_t + plot_h}" stroke="#334155"/>'
        f"{''.join(bars)}"
        "</svg>"
    )


def generate_html_dashboard(summary: dict[str, Any], output_path: Path) -> Path:
    """Writes a self-contained interactive visual analytics report to `output_path`."""
    output_path.parent.mkdir(parents=True, exist_ok=True)

    curve_pts = [(float(p["tenor"]), float(p["zero_rate_pct"])) for p in summary.get("curve_points", [])]
    demand_pts = [(float(p["price"]), float(p["cum_qty"])) for p in summary.get("auction_curve", [])]
    krd_labels = [str(t) for t in summary.get("portfolio_krd_tenors", [])]
    krd_vals = [float(v) for v in summary.get("portfolio_krd_totals", [])]
    bench = summary.get("benchmark", {})

    rows_html = []
    for b in summary.get("bonds", []):
        rows_html.append(
            "<tr>"
            f"<td><code>{html.escape(b['bond_id'])}</code></td>"
            f"<td>{html.escape(b['day_count'])}</td>"
            f"<td class='num'>{b['dirty_price']:.4f}</td>"
            f"<td class='num'>{b['clean_price']:.4f}</td>"
            f"<td class='num'>{b['accrued_interest']:.4f}</td>"
            f"<td class='num'>{b['ytm'] * 100:.3f}%</td>"
            f"<td class='num'>{b['z_spread_bps']:.1f}</td>"
            f"<td class='num'>{b['modified_duration']:.3f}</td>"
            f"<td class='num'>{b['convexity']:.2f}</td>"
            f"<td class='num'>{b['audit_parity_abs_diff']:.2e}</td>"
            "</tr>"
        )

    html_doc = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<title>Yubi High-Precision Bond Pricing Engine — Analytics Report</title>
<style>
  body {{ font-family: -apple-system, BlinkMacSystemFont, "Inter", sans-serif; background:#0b1120; color:#e2e8f0; margin:0; padding:24px; }}
  h1, h2 {{ margin:0 0 12px 0; font-weight:600; }}
  .sub {{ color:#94a3b8; margin-bottom:20px; font-size:14px; }}
  .grid {{ display:grid; grid-template-columns: repeat(auto-fit, minmax(220px, 1fr)); gap:14px; margin-bottom:22px; }}
  .card {{ background:#111827; border:1px solid #1e293b; border-radius:10px; padding:16px; }}
  .kpi-label {{ font-size:12px; color:#94a3b8; text-transform:uppercase; letter-spacing:0.05em; }}
  .kpi-val {{ font-size:24px; font-weight:700; margin-top:6px; color:#38bdf8; }}
  .charts {{ display:grid; grid-template-columns: repeat(auto-fit, minmax(420px, 1fr)); gap:16px; margin-bottom:22px; }}
  table {{ width:100%; border-collapse:collapse; font-size:13px; }}
  th, td {{ padding:8px 10px; border-bottom:1px solid #1e293b; text-align:left; }}
  th {{ color:#94a3b8; font-weight:600; background:#0f172a; }}
  td.num, th.num {{ text-align:right; font-variant-numeric: tabular-nums; }}
  code {{ color:#a5f3fc; }}
</style>
</head>
<body>
  <h1>Yubi Bond Pricing &amp; Demand Elasticity Engine</h1>
  <div class="sub">Dual-Path Rust <code>rust_decimal</code> Audit + Lock-Free Parallel CSR Kernel | Valuation Date: {html.escape(str(summary.get("valuation_date", "")))}</div>

  <div class="grid">
    <div class="card"><div class="kpi-label">Rust CSR Throughput</div><div class="kpi-val">{bench.get("rust_bonds_per_sec", 0):,.0f} bonds/s</div></div>
    <div class="card"><div class="kpi-label">Batch Latency (p50 / p99)</div><div class="kpi-val">{bench.get("rust_p50_ms", 0):.2f} / {bench.get("rust_p99_ms", 0):.2f} ms</div></div>
    <div class="card"><div class="kpi-label">Speedup vs QuantLib C++</div><div class="kpi-val">{bench.get("speedup_vs_quantlib", 0):.1f}x</div></div>
    <div class="card"><div class="kpi-label">Max Decimal-f64 Parity Drift</div><div class="kpi-val">{summary.get("max_parity_drift", 0):.2e}</div></div>
  </div>

  <div class="charts">
    <div class="card"><h2>India Sovereign Zero Curve (%)</h2>{_svg_line_chart(curve_pts, stroke="#38bdf8", x_label="Y", y_label="Zero %")}</div>
    <div class="card"><h2>Portfolio Key-Rate Duration Profile</h2>{_svg_bar_chart(krd_labels, krd_vals, fill="#22c55e")}</div>
    <div class="card"><h2>Primary NCD Order-Book Demand Q(P)</h2>{_svg_line_chart(demand_pts, stroke="#f59e0b", x_label="Price", y_label="Cum Bid Qty (Cr)")}</div>
    <div class="card"><h2>SEBI vs ISDA Leap-Year &amp; RFQ Metrics</h2>
      <pre style="font-size:12px;color:#cbd5e1;white-space:pre-wrap;">{html.escape(json.dumps({"sebi_vs_isda_audit": summary.get("sebi_vs_isda_audit"), "auction_clearing": summary.get("auction_summary"), "rfq_optimal_quote": summary.get("rfq_summary")}, indent=2))}</pre>
    </div>
  </div>

  <div class="card">
    <h2>Multi-Market Heterogeneous Bond Portfolio Valuation</h2>
    <table>
      <thead><tr><th>Bond ID</th><th>Day Count</th><th class="num">Dirty</th><th class="num">Clean</th><th class="num">Accrued</th><th class="num">YTM</th><th class="num">Z-Sprd (bps)</th><th class="num">Mod Dur</th><th class="num">Convexity</th><th class="num">|Dec - f64|</th></tr></thead>
      <tbody>{"".join(rows_html)}</tbody>
    </table>
  </div>
</body>
</html>
"""
    output_path.write_text(html_doc, encoding="utf-8")
    return output_path
