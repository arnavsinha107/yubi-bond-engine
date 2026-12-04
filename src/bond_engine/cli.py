from __future__ import annotations

import json
import time
from datetime import date, timedelta
from pathlib import Path
from typing import Annotated, Any

import numpy as np
import polars as pl
import typer
import uvicorn
from rich.console import Console
from rich.table import Table

from bond_engine.conventions.calendars import year_fraction
from bond_engine.curves.term_structure import bootstrap_curve
from bond_engine.domain.models import (
    BondTermSheet,
    BusinessDayConvention,
    CalendarName,
    DayCountConvention,
    FimmdaSpreadMatrix,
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
from bond_engine.reporting.dashboard import generate_html_dashboard

app = typer.Typer(add_completion=False, help="Yubi High-Precision Bond Pricing Engine CLI")
console = Console()


def _default_data_dir() -> Path:
    return Path(__file__).resolve().parents[2] / "data"


def _load_curve(path: Path) -> tuple[YieldCurveSpec, FimmdaSpreadMatrix | None]:
    raw = json.loads(path.read_text(encoding="utf-8"))
    curve_spec = YieldCurveSpec.model_validate(raw["curve"])
    fimmda = FimmdaSpreadMatrix.model_validate(raw["fimmda_spreads"]) if "fimmda_spreads" in raw else None
    return curve_spec, fimmda


def _load_curve_bundle(
    path: Path,
) -> tuple[YieldCurveSpec, YieldCurveSpec | None, FimmdaSpreadMatrix | None]:
    raw = json.loads(path.read_text(encoding="utf-8"))
    curve_spec = YieldCurveSpec.model_validate(raw["curve"])
    proj_spec = YieldCurveSpec.model_validate(raw["projection_curve"]) if "projection_curve" in raw else None
    fimmda = FimmdaSpreadMatrix.model_validate(raw["fimmda_spreads"]) if "fimmda_spreads" in raw else None
    return curve_spec, proj_spec, fimmda


def _load_curve_bundle(
    path: Path,
) -> tuple[YieldCurveSpec, YieldCurveSpec | None, FimmdaSpreadMatrix | None]:
    raw = json.loads(path.read_text(encoding="utf-8"))
    curve_spec = YieldCurveSpec.model_validate(raw["curve"])
    proj_spec = (
        YieldCurveSpec.model_validate(raw["projection_curve"])
        if "projection_curve" in raw
        else None
    )
    fimmda = FimmdaSpreadMatrix.model_validate(raw["fimmda_spreads"]) if "fimmda_spreads" in raw else None
    return curve_spec, proj_spec, fimmda


def _load_bonds(path: Path) -> list[BondTermSheet]:
    if path.suffix.lower() == ".csv":
        df = pl.read_csv(path)
        return [BondTermSheet.model_validate(row) for row in df.to_dicts()]
    raw = json.loads(path.read_text(encoding="utf-8"))
    items = raw["bonds"] if isinstance(raw, dict) and "bonds" in raw else raw
    return [BondTermSheet.model_validate(item) for item in items]


def _generate_synthetic_portfolio(count: int, val_date: date) -> list[BondTermSheet]:
    rng = np.random.default_rng(42)
    dcs = [
        DayCountConvention.ACT_ACT_SEBI,
        DayCountConvention.ACT_ACT_ICMA,
        DayCountConvention.ACT_ACT_ISDA,
        DayCountConvention.ACT_365_FIXED,
        DayCountConvention.THIRTY_E_360,
    ]
    freqs = [1, 2, 4]
    bonds: list[BondTermSheet] = []
    for i in range(count):
        years = int(rng.integers(2, 16))
        issue_offset = int(rng.integers(90, 900))
        issue_d = val_date - timedelta(days=issue_offset)
        mat_d = date(issue_d.year + years, issue_d.month, min(issue_d.day, 28))
        if mat_d <= val_date + timedelta(days=30):
            mat_d = date(val_date.year + 3, val_date.month, min(val_date.day, 28))
        dc = dcs[i % len(dcs)]
        freq = freqs[i % len(freqs)]
        cpn = float(np.round(rng.uniform(0.055, 0.105), 4))
        sprd = float(np.round(rng.uniform(0.0, 220.0), 1))
        bonds.append(
            BondTermSheet(
                bond_id=f"SYN-{i:06d}",
                issuer="Yubi Benchmark Issuer",
                issue_date=issue_d,
                maturity_date=mat_d,
                coupon_rate=cpn,
                frequency=freq,
                day_count=dc,
                business_day_convention=BusinessDayConvention.UNADJUSTED,
                calendar=CalendarName.WEEKEND_ONLY,
                credit_spread_bps=sprd,
            )
        )
    return bonds


def _run_throughput_benchmark(
    engine: BondPricingEngine,
    val_date: date,
    count: int = 100_000,
) -> dict[str, Any]:
    # Pre-compile realistic heterogeneous base template of 200 distinct schedules, tile to `count`
    t_comp0 = time.perf_counter()
    template_bonds = _generate_synthetic_portfolio(200, val_date)
    tpl_buf = engine.compile_csr_batch(template_bonds)
    compile_bps = len(template_bonds) / max(time.perf_counter() - t_comp0, 1e-9)

    repeats = max(1, count // 200)
    actual_count = repeats * 200
    n_tpl = len(template_bonds)
    cf_per_tpl = len(tpl_buf["cf_amounts"])

    offsets = np.zeros(actual_count + 1, dtype=np.int64)
    tpl_offs = tpl_buf["offsets"]
    for r in range(repeats):
        offsets[r * n_tpl + 1 : (r + 1) * n_tpl + 1] = tpl_offs[1:] + r * cf_per_tpl

    # Unique per-bond credit spreads across all 100,000 bonds so no two bonds share identical roots
    spread_rng = np.random.default_rng(107)
    unique_spreads = np.tile(tpl_buf["credit_spreads"], repeats) + spread_rng.uniform(
        -0.0020, 0.0050, size=actual_count
    )

    big_buf = {
        "offsets": offsets,
        "cf_times": np.tile(tpl_buf["cf_times"], repeats),
        "cf_comp_periods": np.tile(tpl_buf["cf_comp_periods"], repeats),
        "cf_amounts": np.tile(tpl_buf["cf_amounts"], repeats),
        "accrued_interests": np.tile(tpl_buf["accrued_interests"], repeats),
        "face_values": np.tile(tpl_buf["face_values"], repeats),
        "market_dirty_prices": np.tile(tpl_buf["market_dirty_prices"], repeats),
        "frequencies": np.tile(tpl_buf["frequencies"], repeats),
        "compounding_modes": np.tile(tpl_buf["compounding_modes"], repeats),
        "credit_spreads": unique_spreads,
    }

    # Warmup
    engine.price_csr_buffers(big_buf, compute_krd=False)

    latencies_ms: list[float] = []
    for _ in range(7):
        t0 = time.perf_counter()
        engine.price_csr_buffers(big_buf, compute_krd=False)
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)

    lat_arr = np.asarray(latencies_ms, dtype=np.float64)
    p50 = float(np.percentile(lat_arr, 50))
    p95 = float(np.percentile(lat_arr, 95))
    p99 = float(np.percentile(lat_arr, 99))
    rust_bps = actual_count / (p50 / 1000.0)

    # Pure-Python apples-to-apples baseline on 1,000 bonds (PV + safeguarded Newton YTM + ModDur)
    py_sample_n = 1_000
    t_py0 = time.perf_counter()
    py_offs = big_buf["offsets"]
    py_t = big_buf["cf_times"]
    py_p = big_buf["cf_comp_periods"]
    py_a = big_buf["cf_amounts"]
    py_f = big_buf["frequencies"]
    py_s = big_buf["credit_spreads"]
    for i in range(py_sample_n):
        s_idx, e_idx = int(py_offs[i]), int(py_offs[i + 1])
        pv = 0.0
        for j in range(s_idx, e_idx):
            t_j = float(py_t[j])
            r_j = engine.curve.zero_rate(t_j) + float(py_s[i])
            pv += float(py_a[j]) * float(np.exp(-r_j * t_j))
        f_i = max(int(py_f[i]), 1)
        y = 0.07
        for _ in range(12):
            base = 1.0 + y / f_i
            p_val = 0.0
            dp_val = 0.0
            for j in range(s_idx, e_idx):
                m_j = float(py_p[j])
                term = float(py_a[j]) * (base ** (-m_j))
                p_val += term
                dp_val -= (m_j / f_i) * term / base
            diff = p_val - pv
            if abs(diff) < 1e-10 or abs(dp_val) < 1e-14:
                break
            y = max(-f_i + 1e-4, y - diff / dp_val)
    py_elapsed = time.perf_counter() - t_py0
    py_bps = py_sample_n / max(py_elapsed, 1e-9)

    # QuantLib scalar C++/SWIG comparison on 1,000 bonds (imported lazily for benchmark only)
    ql_bps = 0.0
    try:
        import QuantLib as ql  # type: ignore[import-untyped]

        ql_date = ql.Date(val_date.day, val_date.month, val_date.year)
        ql.Settings.instance().evaluationDate = ql_date
        cal = ql.NullCalendar()
        dc = ql.Actual365Fixed()
        ql_dates = [ql_date] + [ql_date + ql.Period(int(round(t * 365)), ql.Days) for t in engine._curve_t]
        ql_rates = [float(engine._curve_r[0])] + [float(r) for r in engine._curve_r]
        ql_curve = ql.YieldTermStructureHandle(ql.ZeroCurve(ql_dates, ql_rates, dc))
        ql_engine = ql.DiscountingBondEngine(ql_curve)

        ql_bonds = []
        for b in template_bonds * 5:  # 1,000 bonds
            iss = ql.Date(b.issue_date.day, b.issue_date.month, b.issue_date.year)
            mat = ql.Date(b.maturity_date.day, b.maturity_date.month, b.maturity_date.year)
            sched = ql.Schedule(
                iss,
                mat,
                ql.Period(ql.Semiannual),
                cal,
                ql.Unadjusted,
                ql.Unadjusted,
                ql.DateGeneration.Backward,
                False,
            )
            bond = ql.FixedRateBond(1, 100.0, sched, [b.coupon_rate], dc)
            bond.setPricingEngine(ql_engine)
            ql_bonds.append(bond)

        t_q0 = time.perf_counter()
        for bond in ql_bonds:
            _ = bond.dirtyPrice()
            y = bond.bondYield(dc, ql.Compounded, ql.Semiannual)
            _ = ql.BondFunctions.duration(bond, y, dc, ql.Compounded, ql.Semiannual)
        ql_elapsed = time.perf_counter() - t_q0
        ql_bps = len(ql_bonds) / max(ql_elapsed, 1e-9)
    except Exception:
        ql_bps = 0.0

    return {
        "count": actual_count,
        "rust_p50_ms": p50,
        "rust_p95_ms": p95,
        "rust_p99_ms": p99,
        "rust_bonds_per_sec": rust_bps,
        "schedule_compile_bonds_per_sec": compile_bps,
        "python_bonds_per_sec": py_bps,
        "quantlib_bonds_per_sec": ql_bps,
        "speedup_vs_python": rust_bps / max(py_bps, 1.0),
        "speedup_vs_quantlib": rust_bps / max(ql_bps, 1.0) if ql_bps > 0 else 0.0,
    }


@app.command("run-all")
def run_all(
    data_dir: Annotated[Path | None, typer.Option(help="Input dataset directory")] = None,
    out_dir: Annotated[Path, typer.Option(help="Output artifacts directory")] = Path("artifacts"),
    bench_count: Annotated[int, typer.Option(help="Batch benchmark bond count")] = 100_000,
) -> None:
    """One-command end-to-end execution: valuation, SEBI audit, elasticity, benchmark & report."""
    t_start = time.perf_counter()
    resolved_data_dir = data_dir or _default_data_dir()
    curve_spec, fimmda = _load_curve(resolved_data_dir / "curves" / "india_fbil_fimmda.json")
    curve = bootstrap_curve(curve_spec)
    val_date = curve_spec.as_of_date
    engine = BondPricingEngine(curve, val_date, fimmda_matrix=fimmda)

    bonds = _load_bonds(resolved_data_dir / "bonds" / "sample_portfolio.json")
    results = [engine.price_single(b) for b in bonds]

    # Display Valuation Table
    table = Table(title="Yubi Multi-Market Bond Valuation & Risk Summary")
    for col in (
        "Bond ID",
        "Basis",
        "Dirty",
        "Clean",
        "Accr",
        "YTM%",
        "YTW%",
        "Z-Sprd",
        "ModDur",
        "OAS",
        "|Dec-f64|",
    ):
        table.add_column(col, justify="right" if col not in ("Bond ID", "Basis") else "left")

    for b, r in zip(bonds, results, strict=True):
        table.add_row(
            r.bond_id,
            b.day_count.value,
            f"{r.dirty_price:.4f}",
            f"{r.clean_price:.4f}",
            f"{r.accrued_interest:.4f}",
            f"{r.ytm * 100:.3f}%",
            f"{r.ytw * 100:.3f}%",
            f"{r.z_spread_bps:.1f}",
            f"{r.modified_duration:.3f}",
            f"{r.oas_bps:.1f}",
            f"{r.audit_parity_abs_diff:.1e}",
        )
    console.print(table)

    # SEBI vs ISDA Leap-Year Audit
    sebi_dcf = year_fraction(
        date(2023, 10, 15),
        date(2024, 4, 15),
        DayCountConvention.ACT_ACT_SEBI,
        ref_start=date(2023, 10, 15),
        ref_end=date(2024, 10, 15),
        freq=2,
    )
    isda_dcf = year_fraction(
        date(2023, 10, 15),
        date(2024, 4, 15),
        DayCountConvention.ACT_ACT_ISDA,
    )
    sebi_vs_isda = {
        "period": "2023-10-15 -> 2024-04-15 (183d across 2024-02-29)",
        "sebi_dcf": sebi_dcf,
        "isda_dcf": isda_dcf,
        "coupon_delta_per_100cr_inr": (sebi_dcf - isda_dcf) * 0.085 * 100_00_00_000,
    }

    # Order-book PED & RFQ Optimal Quote
    demand_raw = json.loads(
        (resolved_data_dir / "demand" / "institutional_order_book.json").read_text(encoding="utf-8")
    )
    book = OrderBookSpec.model_validate(demand_raw["primary_order_book"])
    rfq_req = RfqQuoteRequest.model_validate(demand_raw["rfq_quote_request"])

    ref_bond = results[1] if len(results) > 1 else results[0]
    auction_res = solve_primary_order_book_elasticity(book, ref_bond.modified_duration, ref_bond.ytm)
    rfq_res = solve_rfq_optimal_quote(rfq_req)

    # Analytical Rate Elasticity Check on first bond
    sched0 = engine.build_schedule(bonds[0])
    shocks = analyze_rate_elasticity(
        results[0],
        np.array([c.time_years for c in sched0.cash_flows]),
        np.array([c.comp_periods for c in sched0.cash_flows]),
        np.array([c.total_amount for c in sched0.cash_flows]),
        freq=max(bonds[0].frequency, 1),
    )

    # Dual-Curve OIS/MIBOR FRN Basis Risk Decomposition
    dual_ois_spec, dual_mibor_spec, _ = _load_curve_bundle(
        resolved_data_dir / "curves" / "india_ois_mibor_dual.json"
    )
    dual_engine = BondPricingEngine(
        bootstrap_curve(dual_ois_spec),
        dual_ois_spec.as_of_date,
        projection_curve=bootstrap_curve(dual_mibor_spec) if dual_mibor_spec else None,
        fimmda_matrix=fimmda,
    )
    frn_term = next((b for b in bonds if b.floating_terms is not None), bonds[0])
    dual_curve_frn_audit = dual_engine.analyze_dual_curve_frn_basis(frn_term) | {"bond_id": frn_term.bond_id}

    # Dual-Curve OIS/MIBOR FRN Basis Risk Decomposition
    dual_ois_spec, dual_mibor_spec, _ = _load_curve_bundle(
        resolved_data_dir / "curves" / "india_ois_mibor_dual.json"
    )
    dual_engine = BondPricingEngine(
        bootstrap_curve(dual_ois_spec),
        dual_ois_spec.as_of_date,
        projection_curve=bootstrap_curve(dual_mibor_spec) if dual_mibor_spec else None,
        fimmda_matrix=fimmda,
    )
    frn_term = next((b for b in bonds if b.floating_terms is not None), bonds[0])
    dual_curve_frn_audit = dual_engine.analyze_dual_curve_frn_basis(frn_term) | {
        "bond_id": frn_term.bond_id
    }

    # Parallel CSR Benchmark
    bench = _run_throughput_benchmark(engine, val_date, count=bench_count)

    # Export Parquet, JSON Summary, and HTML Dashboard
    out_dir.mkdir(parents=True, exist_ok=True)
    df_polars, total_dirty, total_dv01 = engine.price_batch_polars(bonds, compute_krd=True)
    df_polars.write_parquet(out_dir / "valuations.parquet")

    krd_totals = np.sum(np.array([r.krd_values for r in results]), axis=0).tolist()
    max_drift = max(r.audit_parity_abs_diff for r in results)

    summary = {
        "valuation_date": val_date.isoformat(),
        "portfolio_total_dirty_neumaier": total_dirty,
        "portfolio_total_dv01_neumaier": total_dv01,
        "max_parity_drift": max_drift,
        "sebi_vs_isda_audit": sebi_vs_isda,
        "dual_curve_frn_audit": dual_curve_frn_audit,
        "curve_points": [
            {"tenor": float(t), "zero_rate_pct": curve.zero_rate(float(t)) * 100.0}
            for t in (0.25, 0.5, 1.0, 2.0, 3.0, 5.0, 7.0, 10.0, 15.0)
        ],
        "portfolio_krd_tenors": list(engine.krd_tenors),
        "portfolio_krd_totals": krd_totals,
        "rate_elasticity_shocks": [
            {
                "shock_bps": s.shock_bps,
                "repriced_dirty": s.repriced_dirty,
                "taylor_approx_dirty": s.taylor_approx_dirty,
                "arc_rate_elasticity": s.arc_rate_elasticity,
            }
            for s in shocks
        ],
        "auction_summary": {
            "clearing_price": auction_res.clearing_price,
            "bid_to_cover": auction_res.bid_to_cover,
            "point_ped_at_clearing": auction_res.point_ped_at_clearing,
            "yield_cross_elasticity": auction_res.yield_cross_elasticity,
            "revenue_maximizing_price": auction_res.revenue_maximizing_price,
        },
        "auction_curve": [
            {"price": p, "cum_qty": q, "ped": e} for p, q, e in auction_res.demand_curve_points
        ],
        "rfq_summary": {
            "side": rfq_res.side,
            "mid_price": rfq_res.mid_price,
            "reservation_price": rfq_res.reservation_price,
            "optimal_quote_price": rfq_res.optimal_quote_price,
            "optimal_markup_bps": rfq_res.optimal_markup_bps,
            "win_probability": rfq_res.win_probability,
            "quote_elasticity_at_opt": rfq_res.quote_elasticity_at_opt,
        },
        "benchmark": bench,
        "bonds": [
            r.model_dump(mode="json") | {"day_count": b.day_count.value}
            for b, r in zip(bonds, results, strict=True)
        ],
        "total_runtime_sec": round(time.perf_counter() - t_start, 3),
    }

    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    dash_path = generate_html_dashboard(summary, out_dir / "dashboard.html")

    console.print(
        f"\n[bold green]Benchmark ({bench['count']:,} bonds):[/] "
        f"p50={bench['rust_p50_ms']:.2f}ms | p95={bench['rust_p95_ms']:.2f}ms | "
        f"p99={bench['rust_p99_ms']:.2f}ms | [cyan]{bench['rust_bonds_per_sec']:,.0f} bonds/s[/] "
        f"([yellow]{bench['speedup_vs_quantlib']:.1f}x vs QuantLib C++[/], "
        f"[yellow]{bench['speedup_vs_python']:.1f}x vs Python[/])"
    )
    console.print(
        f"[bold green]Clearing & RFQ PED:[/] Dutch Clear={auction_res.clearing_price:.2f} "
        f"(PED={auction_res.point_ped_at_clearing:.2f}) | "
        f"RFQ Opt Quote={rfq_res.optimal_quote_price:.4f} (P_win={rfq_res.win_probability:.1%})"
    )
    console.print(
        f"[bold green]Dual-Curve OIS/MIBOR FRN ({frn_term.bond_id}):[/] "
        f"DiscDV01={dual_curve_frn_audit['discount_dv01_per_100']:+.4f} | "
        f"ProjDV01={dual_curve_frn_audit['projection_dv01_per_100']:+.4f} | "
        f"NetDV01={dual_curve_frn_audit['net_parallel_dv01_per_100']:+.4f} | "
        f"ResetDur={dual_curve_frn_audit['effective_reset_duration']:.3f}Y"
    )
    console.print(
        f"[bold green]Artifacts written:[/] {out_dir / 'summary.json'}, "
        f"{out_dir / 'valuations.parquet'}, {dash_path} "
        f"(total {summary['total_runtime_sec']:.2f}s)"
    )


@app.command("price")
def price_custom(
    bonds_file: Annotated[Path, typer.Option("--bonds", help="Path to out-of-sample JSON/CSV bonds")],
    curve_file: Annotated[Path, typer.Option("--curve", help="Path to curve JSON")],
    projection_curve_file: Annotated[
        Path | None, typer.Option("--projection-curve", help="Optional forward projection curve JSON")
    ] = None,
    output_file: Annotated[Path, typer.Option("--out")] = Path("artifacts/custom_valuations.parquet"),
) -> None:
    """Prices arbitrary out-of-sample bond books against single or dual curves."""
    curve_spec, embedded_proj_spec, fimmda = _load_curve_bundle(curve_file)
    proj_spec = embedded_proj_spec
    if projection_curve_file is not None:
        proj_spec, _ = _load_curve(projection_curve_file)
    curve = bootstrap_curve(curve_spec)
    proj_curve = bootstrap_curve(proj_spec) if proj_spec is not None else None
    engine = BondPricingEngine(
        curve,
        curve_spec.as_of_date,
        projection_curve=proj_curve,
        fimmda_matrix=fimmda,
    )
    bonds = _load_bonds(bonds_file)
    df, total_dirty, total_dv01 = engine.price_batch_polars(bonds, compute_krd=True)
    output_file.parent.mkdir(parents=True, exist_ok=True)
    if output_file.suffix.lower() == ".csv":
        df.write_csv(output_file)
    elif output_file.suffix.lower() == ".json":
        df.write_json(output_file)
    else:
        df.write_parquet(output_file)
    console.print(
        f"Priced {len(bonds)} bonds -> {output_file} "
        f"(total_dirty={total_dirty:.4f}, total_dv01={total_dv01:.4f})"
    )


@app.command("bench")
def bench_cmd(
    count: Annotated[int, typer.Option(help="Number of heterogeneous bonds to price")] = 100_000,
    data_dir: Annotated[Path | None, typer.Option()] = None,
) -> None:
    """Runs high-throughput parallel CSR benchmark vs Python & QuantLib C++."""
    resolved_data_dir = data_dir or _default_data_dir()
    curve_spec, fimmda = _load_curve(resolved_data_dir / "curves" / "india_fbil_fimmda.json")
    curve = bootstrap_curve(curve_spec)
    engine = BondPricingEngine(curve, curve_spec.as_of_date, fimmda_matrix=fimmda)
    bench = _run_throughput_benchmark(engine, curve_spec.as_of_date, count=count)
    console.print_json(data=bench)


@app.command("serve")
def serve_cmd(host: str = "127.0.0.1", port: int = 8000) -> None:
    """Launches the interactive FastAPI pricing & RFQ elasticity workbench."""
    uvicorn.run("bond_engine.ui.webapp:app", host=host, port=port, reload=False)


if __name__ == "__main__":
    app()
