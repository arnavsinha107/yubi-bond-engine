**Submission Header:** Problem 1 – High-Precision Bond Pricing Engine  
**Candidate Name:** Arnav Sinha  
**Institution & Roll Identifier:** VIT Vellore | 23BKT0028  
**GitHub Repository Link:** https://github.com/arnavsinha107/yubi-bond-engine  
**Target Commit Hash:** 122f619655eb918101d2460456edabf6eb91e30c

## 1. Problem Definition
Institutional fixed-income desks need deterministic pricing across heterogeneous term sheets, day-count conventions, embedded options, and multi-curve regimes while sustaining real-time RFQ quoting and 100k-bond risk sweeps. Naive setups fail twice: `float64` drift breaks settlement parity (`Dirty != Clean + Accrued`), while OO libraries (QuantLib C++/SWIG) suffer global singleton locks, GIL contention, and cache misses. Western libraries also omit **SEBI Master Circular** Indian NCD rules and **Price Elasticity of Demand (PED)**.

## 2. Solution Approach with Use Case
- **Step 1 — Validation:** Immutable `Pydantic v2` models enforce term-sheet/curve invariants, raising `BondValidationError` on malformed schedules and sanitizing sparse out-of-sample CSV/JSON books.
- **Step 2 — Schedules & Multi-Curves:** Generates bullet, step-up, amortizing PTC, FRN, ICMA short/long stub (`first_coupon_date`, `penultimate_coupon_date`), and ex-dividend schedules across `INDIA_RBI`, `US_SIFMA`, and `TARGET2`; bootstraps `LOG_LINEAR_DF`, `MONOTONE_CUBIC`, or `NSS` curves with separate **OIS Discount vs IBOR/MIBOR Projection** curves plus FIMMDA spreads.
- **Step 3 — Dual-Path Pricing:** Settlement audits run on 128-bit `rust_decimal`; portfolio sweeps run on a zero-allocation CSR + `rayon` kernel with automatic Ho-Lee OAS routing for callable/puttable bonds.
- **Step 4 — Elasticity:** Computes analytical rate elasticity, `sinh`-stabilized Key-Rate Durations, primary NCD Dutch-auction PED/clearing, and RFQ optimal quotes.
- **Trade-off Rationale:** **Rust (`PyO3` + `Maturin`) + Python (`Polars`)** yields C-level multi-core throughput without GIL or JVM GC pauses while keeping orchestration agile.

## 3. User Interface Design
- **CLI (`make run`):** Rich valuation/risk tables, SEBI vs ISDA audit, OIS/MIBOR FRN basis decomposition, auction/RFQ elasticity, and benchmarks in `< 1s`.
- **Report (`artifacts/dashboard.html`):** Offline SVG/HTML dashboard plotting the zero curve, KRD profile, primary demand curve, and parity drift.
- **Interactive Workbench (`make ui`):** FastAPI + SVG console (`/api/v1/scenario`, `/api/v1/price`) with live parallel shift, `2s10s` twist, volatility, day-count, and RFQ inventory sliders.

## 4. System Architecture & Technical Approach
- **Zero-Alloc CSR SoA Core:** Flattens schedules into contiguous `offsets`, `cf_times`, `cf_comp_periods`, and `cf_amounts` NumPy buffers with monotonic FFI bounds validation, evaluated lock-free via `rayon::par_iter` inside `py.allow_threads` using register/stack fast paths.
- **Halley-Newton + Brent Solver:** Analytic $P, P', P''$ derivatives bracketed away from $y = -f$, converging across distressed (`+140%`) and negative (`-4.8%`) yields.
- **SEBI & Dual-Curve Rules:** `ACT/ACT_SEBI` (366-day leap rule), asymmetric `SEBI_NCD` rolls, scheduled-date YTP locks, arbitrary NCD face-value DV01 normalization, and dual-curve FRN Discount/Projection/Basis DV01 decomposition.
- **Calibrated Ho-Lee Lattice:** Closed-form Arrow-Debreu drift $\alpha_i$ matches discount factors to machine epsilon for callable/puttable OAS and Effective Duration/Convexity.
- **Demand Elasticity:** Couples $\varepsilon_{P,(1+y_{\text{eff}})} = -D_{\text{mac}}$ with logistic demand $Q_d(P)$, cross-yield elasticity $\varepsilon_{d,y}$, and RFQ optimization $\max_P (P - P_{\text{res}})P_{\text{win}}(P)$.

## 5. Invariants, Concurrency & Edge Conditions
- **Enforced Invariants:** (1) `Dirty == Clean + Accrued` exact in `Decimal`; (2) `YTM(Price(y)) == y` (`< 1e-11`); (3) `|Decimal - CSR_f64| < 1e-10`; (4) `Price(y=c) == 100` on coupon dates; (5) `Price(y=0) == sum(CF)`; (6) $P_{\text{callable}} \le P_{\text{bullet}} \le P_{\text{puttable}}$; (7) bit-exact determinism via **Neumaier summation**; (8) par-bond nodes reprice to `100.0 ± 1e-10`; (9) Par Floater Theorem (`100.0 ± 1e-7`) and FRN reset cancellation; (10) `dv01_per_100` invariance across `₹100`–`₹1L` face values.
- **Edge Cases & CI:** Feb 29 leap years, 2100 non-leap, sticky EOM, ICMA short/long stubs, ex-dividend negative accrued, malformed FFI offsets, `QuantLib 1.44` parity (`< 1e-9`), **32/32 pytest (0 warnings)**, **7/7 cargo tests**, and **0 ruff/mypy errors** in GitHub Actions CI.

## 6. Empirical Benchmarks & Performance Metrics
- **Environment:** Apple M1 (8 cores, 8 GB RAM), Rust 1.98.0 (`opt-level=3`, thin LTO), Python 3.12, `QuantLib 1.44`.
- **100k Unique-Spread Batch:** Linux Docker (`python:3.12-slim-bookworm`) `p50=30.10ms`, `p99=31.64ms` -> **3,322,398 bonds/s** (`run-all` `0.72s`); macOS M1 `p50=35.69ms`, `p99=37.78ms` -> **2,801,542 bonds/s** (**58.0x** vs QuantLib C++ `48,325/s`; **142.2x** vs Python `19,698/s`).
- **Parity & Compliance:** Max Decimal-vs-f64 drift `4.67e-11`; SEBI vs ISDA leap delta `INR -49,629.46 / 100 Cr` (`8.5%` coupon); FRN dual-curve `NetDV01=+0.0006` (`ResetDur=0.058Y`).

## 7. Trade-Off Analysis & Scalability Limits
- **Trade-offs:** CSR pre-compilation trades ~24 bytes/CF RAM for cache locality; `rust_decimal` trades ~15x speed vs `f64`, isolated to settlement audits.
- **10x Scale Remediation:** Python schedule compilation (`6,583/s`) dominates Rust compute (`3.32M/s`). Remediation: zero-copy Arrow IPC/Parquet via `arrow-rs` across AVX-512 / gRPC workers.

## 8. AI Assistance Audit Log (Mandatory)
- **Tools Used:** Google Antigravity IDE (Gemini) for Rust/Python scaffolding, test synthesis, and documentation.
- **Flawed Logic Caught & Fixed:** Sequential par-bond bootstrapping flat-extrapolated multi-year gaps (`2Y -> 5Y`), leaving a `7.5 bps` error at `5Y`; fixed via coupled `brentq` + PCHIP fixed-point sweeps (`< 1e-10`). Also fixed a `2x` rate-elasticity denominator bug, YTC call-date coupon truncation, unwired `penultimate_coupon_date`/ICMA long-stub splitting, batch CLI option bypass, `face_value` DV01 scaling, and CSR FFI offset bounds.
