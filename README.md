# Yubi Bond Pricing & Demand Elasticity Engine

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
- **7 Day-Count Conventions:** `ACT/ACT_SEBI` (366-day full-period leap rule across all frequencies), `ACT/ACT_ICMA` (Rule 251 reference periods), `ACT/ACT_ISDA`, `ACT/365F`, `ACT/360`, `30/360_US`, `30E/360`.
- **Calendars & Rolls:** `INDIA_RBI`, `US_SIFMA`, `TARGET2`, `WEEKEND_ONLY`; `SEBI_NCD` asymmetric rolls (coupons `Following`, maturity redemption `Preceding`), sticky `EOM`, front/back stubs, ex-dividend record cutoffs.
- **Instruments:** Fixed bullets, Zero-coupon T-Bills/CPs, Step-up/Step-down, Amortizing/PTC principal schedules, Capped/Floored FRNs, Callable/Puttable bonds (exact calibrated Ho-Lee binomial lattice + OAS + Effective Duration/Convexity + YTW).
- **Curves & Spreads:** Sequential Deposit/Zero/Par-Bond bootstrapping (`LOG_LINEAR_DF`, `MONOTONE_CUBIC` PCHIP, `NELSON_SIEGEL_SVENSSON`), plus FIMMDA rating-tenor credit spread interpolation.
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

# Price arbitrary out-of-sample JSON/CSV bond books against any curve
uv run --frozen bond-engine price --bonds data/bonds/sample_portfolio.json --curve data/curves/india_fbil_fimmda.json --out artifacts/custom.parquet

# Run 100,000-bond throughput benchmark vs QuantLib C++ and Python
make bench

# Launch interactive FastAPI UI workbench on http://127.0.0.1:8000
make ui
```

## Empirical Benchmarks (Apple M1, 8 cores, Python 3.12)

- **100,000 Unique-Spread Heterogeneous Bonds (Rust CSR + Rayon):** `p50 = 37.73 ms`, `p95 = 38.61 ms`, `p99 = 38.87 ms` -> **2,650,124 bonds/sec** (**43.8x** faster than QuantLib C++/SWIG, **135.3x** faster than Python Newton-YTM; Python schedule compiler throughput `6,605 bonds/sec`).
- **Dual-Path Numerical Parity (`|Decimal - f64|`):** Max drift `4.67e-11` across all 13 sample instruments (`< 1e-10` enforced by Hypothesis property suite); `QuantLib 1.44` parity `< 1e-9` across all 6 day-count bases, zero-coupon, and amortizing bonds.
