**Submission Header:** Problem 1 – High-Precision Bond Pricing Engine  
**Candidate Name:** Arnav Sinha  
**Institution & Roll Identifier:** [College Name | Roll Number]  
**GitHub Repository Link:** [https://github.com/arnavsinha107/yubi-bond-engine]  
**Target Commit Hash:** [7-to-40 char SHA prior to Sunday 5:00 PM IST]

## 1. Problem Definition
Institutional fixed-income desks require deterministic pricing across heterogeneous term sheets, day-count conventions, embedded options, and curve regimes while sustaining real-time RFQ quoting and 100k-bond risk sweeps. Naive setups fail on two fronts: `float64` drift breaks settlement parity (`Dirty != Clean + Accrued`), while OO libraries (QuantLib C++/SWIG) suffer global singleton locks, GIL contention, and cache misses. Existing Western libraries also omit **SEBI Master Circular** Indian NCD leap-year rules and marketplace **Price Elasticity of Demand (PED)**.

## 2. Solution Approach with Use Case
- **Step 1 — Validation:** Immutable `Pydantic v2` models enforce term-sheet/curve invariants, raising typed `BondValidationError` on invalid schedules.
- **Step 2 — Schedules & Curves:** Generates bullet, step-up, amortizing PTC, FRN, stub, and ex-dividend cash flows across `INDIA_RBI`, `US_SIFMA`, and `TARGET2` calendars; bootstraps `LOG_LINEAR_DF`, `MONOTONE_CUBIC`, or `NSS` curves plus FIMMDA rating spreads.
- **Step 3 — Dual-Path Pricing:** Settlement audits run on 128-bit `rust_decimal`; portfolio sweeps run on a zero-copy CSR + `rayon` parallel kernel.
- **Step 4 — Elasticity:** Computes analytical yield elasticity, Key-Rate Durations, primary NCD Dutch-auction PED/clearing, and MarketAxess-style RFQ optimal quotes.
- **Trade-off Rationale:** **Rust (`PyO3` + `Maturin`) + Python (`Polars`)** delivers C-level multi-core throughput without GIL or JVM GC pauses while keeping orchestration agile.

## 3. User Interface Design
- **CLI (`make run`):** Rich terminal valuation/risk tables, SEBI vs ISDA leap-year audit, auction/RFQ elasticity, and benchmarks in `< 2s`.
- **Report (`artifacts/dashboard.html`):** Offline SVG/HTML dashboard plotting the zero curve, KRD profile, primary demand curve, and parity drift.
- **Workbench (`make ui`):** FastAPI REST API (`/api/v1/price`, `/api/v1/elasticity/rfq`, `/api/v1/elasticity/auction`) for live parameter sensitivity.

## 4. System Architecture & Technical Approach
- **CSR SoA Core:** Flattens ragged schedules into contiguous `offsets`, `cf_times`, `cf_comp_periods`, and `cf_amounts` NumPy buffers evaluated lock-free via `rayon::par_iter` inside `py.allow_threads`.
- **Halley-Newton + Brent Solver:** Uses analytic $P, P', P''$ derivatives with dynamic bracketing away from the $y = -f$ pole, converging across distressed (`+140%`) and negative (`-4.8%`) yields.
- **SEBI Conventions:** Implements `ACT/ACT_SEBI` (366-day annual-window leap rule across all frequencies), asymmetric `SEBI_NCD` rolls (coupons `Following`, maturity `Preceding`), and scheduled-date YTP locks.
- **Calibrated Ho-Lee Lattice:** Closed-form Arrow-Debreu forward drift $\alpha_i$ matches input discount factors to machine epsilon for callable/puttable OAS and Effective Duration/Convexity.
- **Demand Elasticity:** Couples $\varepsilon_{P,(1+y_{\text{eff}})} = -D_{\text{mac}}$ with logistic kernel demand $Q_d(P)$, cross-yield elasticity $\varepsilon_{d,y} = \varepsilon_d(P)\varepsilon_{P,y}$, and RFQ optimization $\max_P (P - P_{\text{res}})P_{\text{win}}(P)$.

## 5. Invariants, Concurrency & Edge Conditions
- **Enforced Invariants:** (1) `Dirty == Clean + Accrued` exact in `Decimal`; (2) `YTM(Price(y)) == y` within `1e-11`; (3) `|Decimal - CSR_f64| < 1e-10`; (4) `Price(y=c) == 100` on coupon dates; (5) `Price(y=0) == sum(CF)`; (6) $P_{\text{callable}} \le P_{\text{bullet}} \le P_{\text{puttable}}$; (7) bit-exact multi-thread determinism via independent workers and sequential **Neumaier compensated summation**.
- **Edge Cases Tested:** Feb 29 leap years, 2100 non-leap century year, sticky EOM, ICMA front stubs, ex-dividend negative accrued, negative/distressed yields, malformed inputs, and `QuantLib 1.44` oracle parity (`< 1e-9` across 5 bases + amortizing).

## 6. Empirical Benchmarks & Performance Metrics
- **Environment:** Apple M1 (8 cores, 8 GB RAM), macOS, Python 3.12.13, Rust 1.98.0 (`opt-level=3`, thin LTO), `QuantLib 1.44`.
- **100,000-Bond Batch:** `p50 = 38.42 ms`, `p95 = 39.30 ms`, `p99 = 39.41 ms` -> **2,602,492 bonds/s** (**51.1x** vs QuantLib C++/SWIG `50,941 bonds/s`; **81.6x** vs Python `31,883 bonds/s`).
- **Parity & Compliance:** Max Decimal-vs-f64 drift `4.67e-11`; SEBI vs ISDA leap-period (`2023-10-15` to `2024-04-15`) delta quantified at `INR -49,629.46` per `100 Cr` notional (`8.5%` coupon).

## 7. Trade-Off Analysis & Scalability Limits
- **Trade-offs:** CSR pre-compilation trades ~30 bytes/cash-flow of RAM for L1/L2 cache locality; `rust_decimal` trades ~15x speed vs `f64`, so it is isolated to settlement audits.
- **10x Scale Bottlenecks & Remediation:** At 1M+ bonds, Python Pydantic ingestion and NumPy CSR packing dominate wall time (`~250 ms` vs `42 ms` compute). Remediation: stream Arrow IPC/Parquet zero-copy via `arrow-rs` and distribute curve scenarios across AVX-512 / gRPC workers.

## 8. AI Assistance Audit Log (Mandatory)
- **Tools Used:** Google Antigravity IDE (Gemini) for Rust/Python scaffolding, test synthesis, and documentation.
- **Flawed Logic Caught & Fixed:** In initial rate-elasticity code (`elasticity/demand.py`), AI normalized $\Delta(1+y/f)/(1+y/f)$ (per-period gross factor) against annualized Macaulay Duration $D_{\text{mac}}$, causing a `2x` error (`-7.577` vs `-3.788`) caught via `pytest` and fixed with annual effective factor $(1+y/f)^f$. Also caught YTC truncation dropping coupons paid *on* the call date (`<` vs `==`), Pydantic v2 wrapping `BondValidationError(ValueError)`, and PyO3 `extension-module` breaking `cargo test` linkage.
