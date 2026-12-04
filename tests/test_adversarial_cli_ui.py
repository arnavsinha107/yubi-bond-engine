from datetime import date
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from typer.testing import CliRunner

from bond_engine.cli import app as cli_app
from bond_engine.domain.models import (
    AmortizationEntry,
    BondTermSheet,
    BondValidationError,
    FloatingRateTerms,
)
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
