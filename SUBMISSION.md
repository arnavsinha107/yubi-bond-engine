**Submission Header:** Problem 1 – High-Precision Bond Pricing Engine  
**Candidate Name:** Arnav Sinha  
**Institution & Roll Identifier:** VIT Vellore | 23BKT0028  
**GitHub Repository Link:** https://github.com/arnavsinha107/yubi-bond-engine  
**Target Commit Hash:** ca2fcea0bc3b4439e794dcb79c2296d285900142

## 1. Problem Definition
Institutional fixed-income desks require deterministic pricing across heterogeneous term sheets, day-count conventions, embedded options, and multi-curve regimes while sustaining real-time RFQ quoting and 100k-bond risk sweeps. Naive setups fail on two fronts: `float64` drift breaks settlement parity (`Dirty != Clean + Accrued`), while OO libraries (QuantLib C++/SWIG) suffer global singleton locks, GIL contention, and cache misses. Existing Western libraries also omit **SEBI Master Circular** Indian NCD leap-year rules and marketplace **Price Elasticity of Demand (PED)**.

## 2. Solution Approach with Use Case
- **Step 1 — Validation:** Immutable `Pydantic v2` models enforce term-sheet/curve invariants, raising typed `BondValidationError` on invalid schedules.
- **Step 2 — Schedules & Multi-Curves:** Generates bullet, step-up, amortizing PTC, FRN, stub, and ex-dividend cash flows across `INDIA_RBI`, `US_SIFMA`, and `TARGET2` calendars; bootstraps `LOG_LINEAR_DF`, `MONOTONE_CUBIC`, or `NSS` curves with separate **OIS Discount vs IBOR/MIBOR Projection** curves plus FIMMDA spreads.
- **Step 3 — Dual-Path Pricing:** Settlement audits run on 128-bit `rust_decimal`; portfolio sweeps run on a zero-copy CSR + `rayon` parallel kernel.
- **Step 4 — Elasticity:** Computes analytical yield elasticity, Key-Rate Durations, primary NCD Dutch-auction PED/clearing, and MarketAxess-style RFQ optimal quotes.
- **Trade-off Rationale:** **Rust (`PyO3` + `Maturin`) + Python (`Polars`)** delivers C-level multi-core throughput without GIL or JVM GC pauses while keeping orchestration agile.

## 3. User Interface Design
- **CLI (`make run`):** Rich terminal valuation/risk tables, SEBI vs ISDA leap-year audit, OIS/MIBOR FRN basis decomposition, auction/RFQ elasticity, and benchmarks in `< 2s`.
- **Report (`artifacts/dashboard.html`):** Offline SVG/HTML dashboard plotting the zero curve, KRD profile, primary demand curve, and parity drift.
- **Interactive Workbench (`make ui`):** FastAPI + inline SVG console (`/api/v1/scenario`, `/api/v1/price`) with live parallel shift, `2s10s` curve twist, volatility, day-count, and RFQ inventory skew sliders.

## 4. System Architecture & Technical Approach
- **CSR SoA Core:** Flattens ragged schedules into contiguous `offsets`, `cf_times`, `cf_comp_periods`, and `cf_amounts` NumPy buffers evaluated lock-free via `rayon::par_iter` inside `py.allow_threads`.
- **Halley-Newton + Brent Solver:** Uses analytic $P, P', P''$ derivatives with dynamic bracketing away from the $y = -f$ pole, converging across distressed (`+140%`) and negative (`-4.8%`) yields.
- **SEBI & Dual-Curve Rules:** Implements `ACT/ACT_SEBI` (366-day leap rule across frequencies), asymmetric `SEBI_NCD` rolls, scheduled-date YTP locks, and dual-curve FRN Discount/Projection/Basis DV01 decomposition.
- **Calibrated Ho-Lee Lattice:** Closed-form Arrow-Debreu drift $\alpha_i$ matches input discount factors to machine epsilon for callable/puttable OAS and Effective Duration/Convexity.
- **Demand Elasticity:** Couples $\varepsilon_{P,(1+y_{\text{eff}})} = -D_{\text{mac}}$ with logistic demand $Q_d(P)$, cross-yield elasticity $\varepsilon_{d,y}$, and RFQ optimization $\max_P (P - P_{\text{res}})P_{\text{win}}(P)$.

## 5. Invariants, Concurrency & Edge Conditions
- **Enforced Invariants:** (1) `Dirty == Clean + Accrued` exact in `Decimal`; (2) `YTM(Price(y)) == y` within `1e-11`; (3) `|Decimal - CSR_f64| < 1e-10`; (4) `Price(y=c) == 100` on coupon dates; (5) `Price(y=0) == sum(CF)`; (6) $P_{\text{callable}} \le P_{\text{bullet}} \le P_{\text{puttable}}$; (7) bit-exact multi-thread determinism via **Neumaier summation**; (8) coupled par-bond nodes reprice to `100.0 ± 1e-10`; (9) Par Floater Theorem (`100.0 ± 1e-7`) and FRN reset-duration cancellation.
- **Edge Cases Tested:** Feb 29 leap years, 2100 century non-leap, sticky EOM, ICMA stubs, ex-dividend negative accrued, negative/distressed yields, and `QuantLib 1.44` parity (`< 1e-9` across 6 bases, zero-coupon, and amortizing).

## 6. Empirical Benchmarks & Performance Metrics
- **Environment:** Apple M1 (8 cores, 8 GB RAM), macOS, Python 3.12.13, Rust 1.98.0 (`opt-level=3`, thin LTO), `QuantLib 1.44`.
- **100,000 Unique-Spread Batch:** `p50 = 38.15 ms`, `p95 = 38.92 ms`, `p99 = 39.05 ms` -> **2,620,986 bonds/s** (**89.7x** vs QuantLib C++/SWIG `29,226 bonds/s`; **130.7x** vs Python Newton-YTM `20,061 bonds/s`).
- **Parity & Compliance:** Max Decimal-vs-f64 drift `4.67e-11`; SEBI vs ISDA leap-period delta `INR -49,629.46` per `100 Cr` (`8.5%` coupon); FRN dual-curve `NetDV01 = +0.0006` (`ResetDur = 0.058Y`).

## 7. Trade-Off Analysis & Scalability Limits
- **Trade-offs:** CSR pre-compilation trades ~24 bytes/CF of RAM for cache locality; `rust_decimal` trades ~15x speed vs `f64`, so it is isolated to settlement audits.
- **10x Scale Bottlenecks & Remediation:** Python schedule compilation (`6,639 bonds/s`) dominates Rust CSR compute (`2.62M bonds/s`). Remediation: stream Arrow IPC/Parquet zero-copy via `arrow-rs` and distribute scenarios across AVX-512 / gRPC workers.

## 8. AI Assistance Audit Log (Mandatory)
- **Tools Used:** Google Antigravity IDE (Gemini) for Rust/Python scaffolding, test synthesis, and documentation.
- **Flawed Logic Caught & Fixed:** Naive sequential par-bond bootstrapping flat-extrapolated inside multi-year gaps (`2Y -> 5Y`), leaving a `7.5 bps` repricing error at `5Y`; fixed via coupled `brentq` + PCHIP fixed-point sweeps (`< 1e-10`). Also fixed a `2x` rate-elasticity denominator bug (`(1+y/f)` vs `(1+y/f)^f`), YTC call-date coupon truncation, Pydantic `ValidationError` wrapping, and PyO3 `extension-module` test linkage.
