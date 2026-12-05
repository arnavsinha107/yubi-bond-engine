import json
from datetime import date
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient
from typer.testing import CliRunner

from bond_engine._core import price_portfolio_csr
from bond_engine.cli import app as cli_app
from bond_engine.curves.term_structure import bootstrap_curve
from bond_engine.domain.models import (
    AmortizationEntry,
    BondTermSheet,
    BondValidationError,
    CurveNode,
    DayCountConvention,
    FloatingRateTerms,
    OptionScheduleEntry,
    YieldCurveSpec,
)
from bond_engine.pricing.engine import BondPricingEngine
from bond_engine.ui.webapp import app as web_app


def test_adversarial_malformed_term_sheets_raise_typed_error() -> None:
    # 1. Maturity before issue
    with pytest.raises(BondValidationError):
        BondTermSheet(
            bond_id="BAD-MAT",
            issue_date=date(2026, 5, 1),
            maturity_date=date(2025, 5, 1),
            coupon_rate=0.08,
        )

    # 2. Invalid amortization weights sum != 1.0
    with pytest.raises(BondValidationError):
        BondTermSheet(
            bond_id="BAD-AMORT",
            issue_date=date(2025, 1, 1),
            maturity_date=date(2027, 1, 1),
            coupon_rate=0.08,
            amortization_schedule=(
                AmortizationEntry(payment_date=date(2026, 1, 1), principal_fraction=0.4),
                AmortizationEntry(payment_date=date(2027, 1, 1), principal_fraction=0.4),
            ),
        )

    # 3. Floating floor > cap
    with pytest.raises(BondValidationError):
        FloatingRateTerms(spread_bps=50.0, floor_rate=0.09, cap_rate=0.06)

    # 4. Zero coupon with non-zero coupon rate
    with pytest.raises(BondValidationError):
        BondTermSheet(
            bond_id="BAD-ZERO",
            issue_date=date(2025, 1, 1),
            maturity_date=date(2027, 1, 1),
            coupon_rate=0.05,
            frequency=0,
        )


def test_cli_out_of_sample_price_command(tmp_path: Path) -> None:
    runner = CliRunner()
    out_file = tmp_path / "out.csv"
    data_dir = Path(__file__).resolve().parents[1] / "data"
    result = runner.invoke(
        cli_app,
        [
            "price",
            "--bonds",
            str(data_dir / "bonds" / "sample_portfolio.json"),
            "--curve",
            str(data_dir / "curves" / "india_fbil_fimmda.json"),
            "--out",
            str(out_file),
        ],
    )
    assert result.exit_code == 0, result.stdout
    assert out_file.exists()
    content = out_file.read_text(encoding="utf-8")
    assert "SEBI-NCD-AAA-2029" in content


def test_fastapi_workbench_endpoints() -> None:
    client = TestClient(web_app)
    assert client.get("/health").status_code == 200
    assert "Scenario Workbench" in client.get("/").text

    payload = {
        "valuation_date": "2026-12-04",
        "curve": {
            "curve_id": "API_TEST",
            "as_of_date": "2026-12-04",
            "nodes": [
                {"tenor_years": 0.5, "rate": 0.065, "instrument": "zero"},
                {"tenor_years": 5.0, "rate": 0.070, "instrument": "zero"},
            ],
        },
        "bond": {
            "bond_id": "API-NCD-1",
            "issue_date": "2024-05-15",
            "maturity_date": "2029-05-15",
            "coupon_rate": 0.0825,
            "frequency": 2,
            "day_count": "ACT/ACT_SEBI",
        },
    }
    resp = client.post("/api/v1/price", json=payload)
    assert resp.status_code == 200
    data = resp.json()
    assert data["bond_id"] == "API-NCD-1"
    assert data["audit_parity_abs_diff"] < 1e-10


def test_face_value_scaling_sebi_ncd_and_batch_options() -> None:
    val_date = date(2026, 12, 4)
    curve = bootstrap_curve(
        YieldCurveSpec(
            curve_id="SEBI_SCALE",
            as_of_date=val_date,
            nodes=(
                CurveNode(tenor_years=0.5, rate=0.064, instrument="zero"),
                CurveNode(tenor_years=5.0, rate=0.070, instrument="zero"),
                CurveNode(tenor_years=10.0, rate=0.073, instrument="zero"),
            ),
        )
    )
    engine = BondPricingEngine(curve, val_date)

    b100 = BondTermSheet(
        bond_id="NCD-100",
        issue_date=date(2024, 5, 15),
        maturity_date=date(2029, 5, 15),
        face_value=100.0,
        coupon_rate=0.085,
        frequency=2,
        day_count=DayCountConvention.ACT_ACT_SEBI,
        credit_spread_bps=65.0,
    )
    b1k = b100.model_copy(update={"bond_id": "NCD-1K", "face_value": 1_000.0})
    b100k = b100.model_copy(update={"bond_id": "NCD-1L", "face_value": 100_000.0})

    r100 = engine.price_single(b100)
    r1k = engine.price_single(b1k)
    r100k = engine.price_single(b100k)

    assert r1k.dirty_price == pytest.approx(r100.dirty_price * 10.0, rel=1e-12)
    assert r100k.dirty_price == pytest.approx(r100.dirty_price * 1000.0, rel=1e-12)
    assert r1k.ytm == pytest.approx(r100.ytm, abs=1e-12)
    assert r100k.ytm == pytest.approx(r100.ytm, abs=1e-12)
    # DV01 per 100 face value must be invariant across face_value lot sizes
    assert r1k.dv01_per_100 == pytest.approx(r100.dv01_per_100, rel=1e-12)
    assert r100k.dv01_per_100 == pytest.approx(r100.dv01_per_100, rel=1e-12)
    assert r100k.audit_parity_abs_diff < 1e-8

    # Batch Polars pricing must honor embedded options identically to price_single
    callable_b = b100.model_copy(
        update={
            "bond_id": "BATCH-CALL",
            "coupon_rate": 0.092,
            "call_schedule": (
                OptionScheduleEntry(effective_date=date(2027, 11, 15), strike_clean_price=100.0),
            ),
        }
    )
    r_call = engine.price_single(callable_b)
    df, total_dirty, _ = engine.price_batch_polars([b100, callable_b])
    row_call = df.filter(df["bond_id"] == "BATCH-CALL").to_dicts()[0]
    assert row_call["dirty_price"] == pytest.approx(r_call.dirty_price, abs=1e-12)
    assert row_call["ytw"] == pytest.approx(r_call.ytw, abs=1e-12)
    assert row_call["effective_duration"] == pytest.approx(r_call.effective_duration, abs=1e-12)
    assert total_dirty == pytest.approx(r100.dirty_price + r_call.dirty_price, abs=1e-11)


def test_rust_csr_ffi_rejects_malformed_offsets_without_panic() -> None:
    times = np.array([0.5, 1.0], dtype=np.float64)
    periods = np.array([1.0, 2.0], dtype=np.float64)
    amounts = np.array([4.0, 104.0], dtype=np.float64)
    accrued = np.array([0.0], dtype=np.float64)
    faces = np.array([100.0], dtype=np.float64)
    mkt = np.array([np.nan], dtype=np.float64)
    freqs = np.array([2], dtype=np.int32)
    modes = np.array([0], dtype=np.int32)
    spreads = np.array([0.0], dtype=np.float64)
    tenors = np.array([0.5, 5.0], dtype=np.float64)
    zeros = np.array([0.06, 0.07], dtype=np.float64)
    krds = np.array([1.0], dtype=np.float64)

    for bad_offsets in (
        np.array([-1, 2], dtype=np.int64),
        np.array([0, 99], dtype=np.int64),
        np.array([2, 1], dtype=np.int64),
    ):
        with pytest.raises(ValueError):
            price_portfolio_csr(
                bad_offsets,
                times,
                periods,
                amounts,
                accrued,
                faces,
                mkt,
                freqs,
                modes,
                spreads,
                tenors,
                zeros,
                0,
                krds,
                1.0,
                False,
            )


def test_cli_sparse_csv_with_json_option_schedule(tmp_path: Path) -> None:
    csv_file = tmp_path / "sparse_bonds.csv"
    call_json = json.dumps([{"effective_date": "2028-05-15", "strike_clean_price": 100.0}]).replace(
        '"', '""'
    )
    csv_file.write_text(
        "bond_id,issue_date,maturity_date,coupon_rate,frequency,day_count,credit_spread_bps,call_schedule\n"
        f'CSV-CALL-1,2024-05-15,2030-05-15,0.091,2,ACT/ACT_SEBI,,"{call_json}"\n'
        "CSV-BULLET-2,2025-01-15,2029-01-15,0.078,2,ACT/365F,45.0,\n",
        encoding="utf-8",
    )
    out_json = tmp_path / "out.json"
    data_dir = Path(__file__).resolve().parents[1] / "data"
    runner = CliRunner()
    res = runner.invoke(
        cli_app,
        [
            "price",
            "--bonds",
            str(csv_file),
            "--curve",
            str(data_dir / "curves" / "india_fbil_fimmda.json"),
            "--out",
            str(out_json),
        ],
    )
    assert res.exit_code == 0, res.stdout
    rows = json.loads(out_json.read_text(encoding="utf-8"))
    assert len(rows) == 2
    assert rows[0]["bond_id"] == "CSV-CALL-1"
    assert rows[0]["ytw"] <= rows[0]["ytm"] + 1e-9
