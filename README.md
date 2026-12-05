# Yubi Bond Pricing & Demand Elasticity Engine

[![CI](https://github.com/arnavsinha107/yubi-bond-engine/actions/workflows/ci.yml/badge.svg)](https://github.com/arnavsinha107/yubi-bond-engine/actions/workflows/ci.yml)

**Problem Statement 1 — High-Precision Bond Pricing Engine**

A deterministic, dual-path hybrid **Rust + Python** fixed-income valuation, risk, and demand-elasticity engine built to eliminate the structural bottlenecks of traditional enterprise setups (**QuantLib C++/SWIG** global singletons & pointer-chasing, and **OpenGamma Strata** JVM GC object churn) while natively supporting **SEBI / FIMMDA / FBIL** Indian debt market regulations alongside **ISDA / ICMA / US / TARGET2** conventions.

## Architecture Overview

```text
[ Term Sheets / Market Curves / Order Books (Pydantic v2 Validation) ]
                               │
                               ▼
[ Schedule & Curve Compiler (Python: SEBI/ICMA/Stubs/Ex-Div/Bootstrap) ]
            │                                       │
            ▼                                       ▼
[ Exact 128-bit Audit Path ]          [ Zero-Copy CSR + SoA Batch Kernel ]
  Rust `rust_decimal` (28-digit)        Rust `rayon` (`py.allow_threads`)
  Zero IEEE-754 settlement drift        Parallel YTM/Z-Spread/KRD + Neumaier
            │                                       │
            └──────────< Parity < 1e-10 >───────────┘
                               │
                               ▼
[ Polars DataFrame + Parquet + FastAPI Workbench + HTML Visual Report ]
```

### Core Capabilities
- **7 Day-Count Conventions:** `ACT/ACT_SEBI` (366-day full-period leap rule across all frequencies), `ACT/ACT_ICMA` (Rule 251 reference periods including exact multi-subperiod long front/back stubs), `ACT/ACT_ISDA`, `ACT/365F`, `ACT/360`, `30/360_US`, `30E/360`.
- **Calendars & Rolls:** `INDIA_RBI`, `US_SIFMA`, `TARGET2`, `WEEKEND_ONLY`; `SEBI_NCD` asymmetric rolls (coupons `Following`, maturity redemption `Preceding`), sticky `EOM`, `first_coupon_date` & `penultimate_coupon_date` stubs, ex-dividend record cutoffs.
- **Instruments:** Fixed bullets, Zero-coupon T-Bills/CPs, Step-up/Step-down, Amortizing/PTC principal schedules, Capped/Floored FRNs, Callable/Puttable bonds (exact calibrated Ho-Lee binomial lattice + OAS + Effective Duration/Convexity + YTW, routed automatically in both single and batch Polars/CLI modes), and arbitrary SEBI NCD face values (`₹100`, `₹1,000`, `₹1,00,000`).
- **Curves & Multi-Curve FRNs:** Coupled exact Deposit/Zero/Par-Bond bootstrapping (`LOG_LINEAR_DF`, `MONOTONE_CUBIC` PCHIP with global fixed-point refinement, `NELSON_SIEGEL_SVENSSON`), plus independent **OIS Discount vs IBOR/MIBOR Forward Projection** (`--projection-curve`) with Discount/Projection/Basis DV01 decomposition and FIMMDA spread matrices.
- **Interactive Scenario Workbench (`make ui`):** Live FastAPI + inline SVG console (`/api/v1/scenario`) with parallel shift, `2s10s` curve twist, volatility, day-count, and RFQ inventory skew sliders.
- **Price Elasticity of Demand:** Exact analytical rate elasticity ($\varepsilon = -D_{\text{mac}}$), Key-Rate Durations, primary NCD institutional order-book PED & Dutch-auction uniform clearing, and MarketAxess-style RFQ optimal quoting with Ho-Stoll inventory skew.

## One-Command Execution (< 3 seconds)

```bash
make run
```

Or via Docker (`Dockerfile` with pinned `uv.lock` + `Cargo.lock`):

```bash
docker build -t yubi-bond-engine .
docker run --rm yubi-bond-engine
```

Outputs generated under `artifacts/`:
- `artifacts/summary.json` — Valuation summary, SEBI vs ISDA leap-year audit, auction/RFQ elasticity, and benchmarks.
- `artifacts/valuations.parquet` — Portfolio valuations and risk metrics via Polars.
- `artifacts/dashboard.html` — Self-contained interactive visual report.

## Additional Commands

```bash
# Run full Rust unit tests + Python QuantLib parity + Hypothesis invariant suites
make test

# Price arbitrary out-of-sample JSON/CSV bond books (single or dual OIS/MIBOR curves)
uv run --frozen bond-engine price --bonds data/bonds/sample_portfolio.json --curve data/curves/india_ois_mibor_dual.json --out artifacts/custom.parquet

# Run 100,000-bond throughput benchmark vs QuantLib C++ and Python
make bench

# Launch interactive FastAPI UI scenario workbench on http://127.0.0.1:8000
make ui

# Inspect linting
make lint
```

## Empirical Benchmarks (Apple M1 & Linux Docker `python:3.12-slim-bookworm`)

- **100,000 Unique-Spread Heterogeneous Bonds (Zero-Alloc Rust CSR + Rayon):**
  - **Linux Docker:** `p50 = 30.10 ms`, `p95 = 31.48 ms`, `p99 = 31.64 ms` -> **3,322,398 bonds/sec** (`run-all` end-to-end in `0.72 s`).
  - **macOS Apple M1:** `p50 = 35.69 ms`, `p95 = 37.57 ms`, `p99 = 37.78 ms` -> **2,801,542 bonds/sec** (**58.0x** faster than QuantLib C++/SWIG, **142.2x** faster than Python Newton-YTM; `run-all` end-to-end in `0.49 s`).
- **Dual-Path Numerical Parity & Static Rigor:** Max `|Decimal - f64|` drift `4.67e-11` (`< 1e-10` enforced by Hypothesis); `QuantLib 1.44` parity `< 1e-9` across all 6 day-count bases, zero-coupon, amortizing, and ICMA long front/back stubs; **7/7 Rust tests**, **32/32 Python tests (0 warnings)**, **0 `ruff` & 0 `mypy` errors**.
- **Dual-Curve OIS/MIBOR FRN Audit (`FRN-CAPPED-2029`):** `DiscDV01 = +0.0258`, `ProjDV01 = -0.0252`, `NetDV01 = +0.0006` (`ResetDur = 0.058Y`).
