use crate::csr_batch::interp_zero_rate;
use crate::solvers::solve_ytm_safeguarded;

#[derive(Debug, Clone)]
pub struct LatticeOptionResult {
    pub option_dirty_price: f64,
    pub option_clean_price: f64,
    pub straight_dirty_price: f64,
    pub straight_clean_price: f64,
    pub embedded_option_value: f64,
    pub effective_duration: f64,
    pub effective_convexity: f64,
    pub oas_bps: f64,
}

/// Calibrates a Ho-Lee short-rate binomial tree to exact input zero discount factors
/// and performs backward induction with embedded Call / Put schedules.
///
/// Positive `call_times`/`call_prices` cap clean continuation value (`min(clean, call_price)`).
/// Positive `put_times`/`put_prices` floor clean continuation value (`max(clean, put_price)`).
#[allow(clippy::too_many_arguments)]
pub fn price_lattice_with_shift(
    cf_times: &[f64],
    cf_amounts: &[f64],
    maturity_t: f64,
    accrued_at_settlement: f64,
    curve_tenors: &[f64],
    curve_zeros: &[f64],
    interp_mode: i32,
    sigma: f64,
    steps: usize,
    oas_decimal: f64,
    parallel_shift: f64,
    call_start_t: f64,
    call_prices_t: &[f64],
    call_strikes: &[f64],
    put_start_t: f64,
    put_prices_t: &[f64],
    put_strikes: &[f64],
) -> (f64, f64) {
    let m = steps.max(12);
    if maturity_t <= 0.0 || cf_amounts.is_empty() {
        return (0.0, 0.0);
    }
    let dt = maturity_t / (m as f64);
    let sqrt_dt = dt.sqrt();
    let vol_step = sigma.max(0.0) * sqrt_dt;

    // 1. Exact target discount factors on the tree grid (matching curve + OAS + parallel shift)
    let mut dfs = vec![1.0_f64; m + 1];
    for i in 1..=m {
        let t = (i as f64) * dt;
        let r = interp_zero_rate(curve_tenors, curve_zeros, t, interp_mode) + oas_decimal + parallel_shift;
        dfs[i] = (-r * t).exp();
    }

    // 2. Forward calibration of Ho-Lee drift alpha[i] via Arrow-Debreu state prices Q[i][j]
    let mut alphas = vec![0.0_f64; m];
    let mut q_curr = vec![1.0_f64];
    for i in 0..m {
        let mut weighted_sum = 0.0_f64;
        for (j, &q_val) in q_curr.iter().enumerate() {
            let state_offset = ((2 * j) as f64) - (i as f64);
            let local_disc = (-vol_step * state_offset * dt).exp();
            weighted_sum += q_val * local_disc;
        }
        let target_df = dfs[i + 1].max(1e-15);
        let alpha_i = (weighted_sum / target_df).ln() / dt;
        alphas[i] = alpha_i;

        // Propagate Arrow-Debreu prices to step i+1
        let mut q_next = vec![0.0_f64; i + 2];
        for (j, &q_val) in q_curr.iter().enumerate() {
            let state_offset = ((2 * j) as f64) - (i as f64);
            let r_ij = alpha_i + vol_step * state_offset;
            let disc = 0.5 * (-r_ij * dt).exp();
            q_next[j] += q_val * disc;
            q_next[j + 1] += q_val * disc;
        }
        q_curr = q_next;
    }

    // 3. Bucket cash flows into lattice steps
    // Cash flows at t == 0? Include directly; cash flows in ((i-1)*dt, i*dt] attach at step i (discounted proportionally if intra-step)
    let mut step_cfs = vec![0.0_f64; m + 1];
    let mut step_coupons_only = vec![0.0_f64; m + 1];
    for k in 0..cf_amounts.len() {
        let t = cf_times[k];
        let amt = cf_amounts[k];
        let step_idx = ((t / dt).round() as usize).clamp(0, m);
        step_cfs[step_idx] += amt;
        if k + 1 < cf_amounts.len() {
            step_coupons_only[step_idx] += amt;
        }
    }

    // Estimate linear accrued interest along tree steps for clean-price exercise checks
    let mut coupon_times: Vec<f64> = vec![0.0];
    let mut coupon_vals: Vec<f64> = vec![0.0];
    for k in 0..cf_amounts.len() {
        if cf_times[k] > 1e-9 && k + 1 < cf_amounts.len() {
            coupon_times.push(cf_times[k]);
            coupon_vals.push(cf_amounts[k]);
        }
    }
    if cf_times.last().copied().unwrap_or(0.0) > coupon_times.last().copied().unwrap_or(0.0) {
        coupon_times.push(*cf_times.last().unwrap());
        coupon_vals.push(0.0);
    }

    let approx_accrued_at_step = |i: usize| -> f64 {
        if i == 0 {
            return accrued_at_settlement;
        }
        let t = (i as f64) * dt;
        for w in 0..coupon_times.len().saturating_sub(1) {
            let t0 = coupon_times[w];
            let t1 = coupon_times[w + 1];
            if t > t0 && t < t1 - 1e-9 {
                let c_next = coupon_vals[w + 1];
                return c_next * ((t - t0) / (t1 - t0)).clamp(0.0, 1.0);
            }
        }
        0.0
    };

    let lookup_strike = |t: f64, start_t: f64, times: &[f64], strikes: &[f64]| -> Option<f64> {
        if strikes.is_empty() || t < start_t - 1e-9 || t >= maturity_t - 1e-9 {
            return None;
        }
        let mut active: Option<f64> = None;
        for idx in 0..times.len() {
            if t >= times[idx] - 1e-9 {
                active = Some(strikes[idx]);
            }
        }
        active
    };

    // 4. Backward induction for BOTH embedded-option bond and straight option-free bond
    let mut v_opt = vec![step_cfs[m]; m + 1];
    let mut v_str = vec![step_cfs[m]; m + 1];

    for i in (0..m).rev() {
        let t = (i as f64) * dt;
        let alpha_i = alphas[i];
        let mut next_opt = vec![0.0_f64; i + 1];
        let mut next_str = vec![0.0_f64; i + 1];

        let accr = approx_accrued_at_step(i);
        let call_k = lookup_strike(t, call_start_t, call_prices_t, call_strikes);
        let put_k = lookup_strike(t, put_start_t, put_prices_t, put_strikes);
        let cf_i = step_cfs[i];

        for j in 0..=i {
            let state_offset = ((2 * j) as f64) - (i as f64);
            let r_ij = alpha_i + vol_step * state_offset;
            let disc = 0.5 * (-r_ij * dt).exp();

            let cont_str = disc * (v_str[j] + v_str[j + 1]);
            next_str[j] = cont_str + cf_i;

            let cont_opt = disc * (v_opt[j] + v_opt[j + 1]);
            // Exercise decision compares clean continuation value against clean strike
            let mut clean_ex = cont_opt - accr;
            if let Some(ck) = call_k {
                if clean_ex > ck {
                    clean_ex = ck;
                }
            }
            if let Some(pk) = put_k {
                if clean_ex < pk {
                    clean_ex = pk;
                }
            }
            next_opt[j] = (clean_ex + accr) + cf_i;
        }

        v_opt = next_opt;
        v_str = next_str;
    }

    (v_opt[0], v_str[0])
}

#[allow(clippy::too_many_arguments)]
pub fn evaluate_embedded_option_bond(
    cf_times: &[f64],
    cf_amounts: &[f64],
    maturity_t: f64,
    accrued_at_settlement: f64,
    curve_tenors: &[f64],
    curve_zeros: &[f64],
    interp_mode: i32,
    sigma: f64,
    steps: usize,
    credit_spread: f64,
    market_clean_price: Option<f64>,
    call_start_t: f64,
    call_prices_t: &[f64],
    call_strikes: &[f64],
    put_start_t: f64,
    put_prices_t: &[f64],
    put_strikes: &[f64],
) -> LatticeOptionResult {
    // Solve OAS if market_clean_price is provided, otherwise evaluate at `credit_spread`
    let solved_oas = if let Some(mkt_clean) = market_clean_price {
        let target_dirty = mkt_clean + accrued_at_settlement;
        let mut lo = -0.25_f64;
        let mut hi = 0.50_f64;
        let f_oas = |s: f64| -> f64 {
            let (p, _) = price_lattice_with_shift(
                cf_times, cf_amounts, maturity_t, accrued_at_settlement,
                curve_tenors, curve_zeros, interp_mode, sigma, steps, s, 0.0,
                call_start_t, call_prices_t, call_strikes,
                put_start_t, put_prices_t, put_strikes,
            );
            p - target_dirty
        };
        let mut flo = f_oas(lo);
        let mut fhi = f_oas(hi);
        let mut guard = 0;
        while flo * fhi > 0.0 && guard < 10 {
            if flo < 0.0 {
                lo -= 0.25;
                flo = f_oas(lo);
            } else {
                hi += 0.50;
                fhi = f_oas(hi);
            }
            guard += 1;
        }
        if flo * fhi <= 0.0 {
            for _ in 0..50 {
                let mid = 0.5 * (lo + hi);
                let fmid = f_oas(mid);
                if fmid.abs() < 1e-9 || (hi - lo).abs() < 1e-10 {
                    lo = mid;
                    hi = mid;
                    break;
                }
                if fmid > 0.0 {
                    lo = mid;
                } else {
                    hi = mid;
                }
            }
            0.5 * (lo + hi)
        } else {
            credit_spread
        }
    } else {
        credit_spread
    };

    let (opt_dirty, str_dirty) = price_lattice_with_shift(
        cf_times, cf_amounts, maturity_t, accrued_at_settlement,
        curve_tenors, curve_zeros, interp_mode, sigma, steps, solved_oas, 0.0,
        call_start_t, call_prices_t, call_strikes,
        put_start_t, put_prices_t, put_strikes,
    );

    let shift = 1e-4; // 1 bp for effective duration / convexity
    let (p_up, _) = price_lattice_with_shift(
        cf_times, cf_amounts, maturity_t, accrued_at_settlement,
        curve_tenors, curve_zeros, interp_mode, sigma, steps, solved_oas, shift,
        call_start_t, call_prices_t, call_strikes,
        put_start_t, put_prices_t, put_strikes,
    );
    let (p_dn, _) = price_lattice_with_shift(
        cf_times, cf_amounts, maturity_t, accrued_at_settlement,
        curve_tenors, curve_zeros, interp_mode, sigma, steps, solved_oas, -shift,
        call_start_t, call_prices_t, call_strikes,
        put_start_t, put_prices_t, put_strikes,
    );

    let eff_dur = if opt_dirty > 0.0 {
        (p_dn - p_up) / (2.0 * opt_dirty * shift)
    } else {
        0.0
    };
    let eff_conv = if opt_dirty > 0.0 {
        (p_dn + p_up - 2.0 * opt_dirty) / (opt_dirty * shift * shift)
    } else {
        0.0
    };

    // Keep unused import check happy when building cleanly
    let _ = solve_ytm_safeguarded;

    LatticeOptionResult {
        option_dirty_price: opt_dirty,
        option_clean_price: opt_dirty - accrued_at_settlement,
        straight_dirty_price: str_dirty,
        straight_clean_price: str_dirty - accrued_at_settlement,
        embedded_option_value: (str_dirty - opt_dirty).abs(),
        effective_duration: eff_dur,
        effective_convexity: eff_conv,
        oas_bps: solved_oas * 10000.0,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_callable_puttable_arbitrage_bounds() {
        let times = vec![0.5, 1.0, 1.5, 2.0, 2.5, 3.0];
        let amounts = vec![4.5, 4.5, 4.5, 4.5, 4.5, 104.5];
        let tenors = vec![0.5, 1.0, 2.0, 3.0, 5.0];
        let zeros = vec![0.06, 0.062, 0.064, 0.065, 0.068];

        let call_res = evaluate_embedded_option_bond(
            &times, &amounts, 3.0, 0.0, &tenors, &zeros, 0,
            0.012, 72, 0.0, None,
            1.0, &[1.0], &[100.0],
            999.0, &[], &[],
        );
        let put_res = evaluate_embedded_option_bond(
            &times, &amounts, 3.0, 0.0, &tenors, &zeros, 0,
            0.012, 72, 0.0, None,
            999.0, &[], &[],
            1.0, &[1.0], &[100.0],
        );

        assert!(call_res.option_dirty_price <= call_res.straight_dirty_price + 1e-10);
        assert!(put_res.option_dirty_price >= put_res.straight_dirty_price - 1e-10);

        // Zero volatility limit converges to straight bond (with intrinsic call/put check)
        let zero_vol_put = evaluate_embedded_option_bond(
            &times, &amounts, 3.0, 0.0, &tenors, &zeros, 0,
            0.0, 72, 0.0, None,
            999.0, &[], &[],
            1.0, &[1.0], &[90.0], // deeply OTM put
        );
        assert!((zero_vol_put.option_dirty_price - zero_vol_put.straight_dirty_price).abs() < 1e-9);
    }
}
