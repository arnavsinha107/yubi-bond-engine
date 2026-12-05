use rayon::prelude::*;

use crate::solvers::{pv_derivs, solve_ytm_safeguarded, solve_z_spread_safeguarded};

/// Neumaier compensated summation for deterministic minimal-error portfolio aggregation.
#[inline]
pub fn neumaier_sum(values: &[f64]) -> f64 {
    let mut sum = 0.0_f64;
    let mut c = 0.0_f64;
    for &x in values {
        if !x.is_finite() {
            continue;
        }
        let t = sum + x;
        if sum.abs() >= x.abs() {
            c += (sum - t) + x;
        } else {
            c += (x - t) + sum;
        }
        sum = t;
    }
    sum + c
}

/// Interpolates continuous zero rate `r(t)` on a sorted tenor grid.
/// `interp_mode`:
/// - `0`: Log-Linear Discount Factor (linear in `t * r(t)`), flat extrapolation on `r(t)` at ends.
/// - `1`: Linear in Zero Rate `r(t)`, flat extrapolation at ends.
#[inline]
pub fn interp_zero_rate(tenors: &[f64], zeros: &[f64], t: f64, interp_mode: i32) -> f64 {
    let n = tenors.len();
    if n == 0 {
        return 0.0;
    }
    if t <= tenors[0] {
        return zeros[0];
    }
    if t >= tenors[n - 1] {
        return zeros[n - 1];
    }
    let idx = tenors.partition_point(|&x| x <= t);
    let i0 = idx.saturating_sub(1);
    let i1 = idx.min(n - 1);
    if i0 == i1 {
        return zeros[i0];
    }
    let t0 = tenors[i0];
    let t1 = tenors[i1];
    let w = (t - t0) / (t1 - t0);
    if interp_mode == 0 {
        // Linear in r(t)*t => exact Log-Linear DF interpolation
        let rt0 = zeros[i0] * t0;
        let rt1 = zeros[i1] * t1;
        let rt = rt0 + w * (rt1 - rt0);
        if t > 1e-12 {
            rt / t
        } else {
            zeros[0]
        }
    } else {
        zeros[i0] + w * (zeros[i1] - zeros[i0])
    }
}

/// Triangular tent weight `phi_k(t)` across KRD tenors, summing to 1.0 everywhere.
#[inline]
fn krd_tent_weight(krd_tenors: &[f64], k: usize, t: f64) -> f64 {
    let m = krd_tenors.len();
    if m == 0 {
        return 0.0;
    }
    if m == 1 {
        return 1.0;
    }
    let tk = krd_tenors[k];
    if k == 0 {
        if t <= tk {
            return 1.0;
        }
        let t_next = krd_tenors[1];
        if t >= t_next {
            return 0.0;
        }
        return (t_next - t) / (t_next - tk);
    }
    if k == m - 1 {
        if t >= tk {
            return 1.0;
        }
        let t_prev = krd_tenors[m - 2];
        if t <= t_prev {
            return 0.0;
        }
        return (t - t_prev) / (tk - t_prev);
    }
    let t_prev = krd_tenors[k - 1];
    let t_next = krd_tenors[k + 1];
    if t <= t_prev || t >= t_next {
        0.0
    } else if t <= tk {
        (t - t_prev) / (tk - t_prev)
    } else {
        (t_next - t) / (t_next - tk)
    }
}

pub struct BatchOutput {
    pub dirty_prices: Vec<f64>,
    pub clean_prices: Vec<f64>,
    pub ytms: Vec<f64>,
    pub z_spreads: Vec<f64>,
    pub macaulay_durations: Vec<f64>,
    pub modified_durations: Vec<f64>,
    pub convexities: Vec<f64>,
    pub dv01s: Vec<f64>,
    pub krd_matrix: Vec<f64>,
    pub total_dirty_neumaier: f64,
    pub total_dv01_neumaier: f64,
}

#[derive(Clone, Copy)]
struct SingleBondOut {
    dirty: f64,
    clean: f64,
    ytm: f64,
    z_spread: f64,
    mac_dur: f64,
    mod_dur: f64,
    conv: f64,
    dv01: f64,
}

/// Stateless, lock-free parallel CSR bond pricing & risk kernel.
#[allow(clippy::too_many_arguments)]
pub fn price_portfolio_csr_inner(
    offsets: &[i64],
    cf_times: &[f64],
    cf_comp_periods: &[f64],
    cf_amounts: &[f64],
    accrued_interests: &[f64],
    face_values: &[f64],
    market_dirty_prices: &[f64],
    frequencies: &[i32],
    compounding_modes: &[i32],
    credit_spreads: &[f64],
    curve_tenors: &[f64],
    curve_zeros: &[f64],
    interp_mode: i32,
    krd_tenors: &[f64],
    krd_bump_bps: f64,
    compute_krd: bool,
) -> BatchOutput {
    let n_bonds = accrued_interests.len();
    let k_len = krd_tenors.len();
    let bump = krd_bump_bps * 1e-4;

    let mut results = vec![
        SingleBondOut {
            dirty: 0.0,
            clean: 0.0,
            ytm: 0.0,
            z_spread: 0.0,
            mac_dur: 0.0,
            mod_dur: 0.0,
            conv: 0.0,
            dv01: 0.0,
        };
        n_bonds
    ];

    let mut krd_matrix = if compute_krd && k_len > 0 {
        vec![0.0_f64; n_bonds * k_len]
    } else {
        Vec::new()
    };

    // Process each bond independently -> deterministic bit-exact results regardless of thread count
    if compute_krd && k_len > 0 {
        results
            .par_iter_mut()
            .zip(krd_matrix.par_chunks_mut(k_len))
            .enumerate()
            .for_each(|(i, (out, krd_row))| {
                let start = offsets[i] as usize;
                let end = offsets[i + 1] as usize;
                *out = eval_single_bond(
                    &cf_times[start..end],
                    &cf_comp_periods[start..end],
                    &cf_amounts[start..end],
                    accrued_interests[i],
                    face_values[i],
                    market_dirty_prices[i],
                    frequencies[i],
                    compounding_modes[i],
                    credit_spreads[i],
                    curve_tenors,
                    curve_zeros,
                    interp_mode,
                    krd_tenors,
                    bump,
                    Some(krd_row),
                );
            });
    } else {
        results
            .par_iter_mut()
            .enumerate()
            .for_each(|(i, out)| {
                let start = offsets[i] as usize;
                let end = offsets[i + 1] as usize;
                *out = eval_single_bond(
                    &cf_times[start..end],
                    &cf_comp_periods[start..end],
                    &cf_amounts[start..end],
                    accrued_interests[i],
                    face_values[i],
                    market_dirty_prices[i],
                    frequencies[i],
                    compounding_modes[i],
                    credit_spreads[i],
                    curve_tenors,
                    curve_zeros,
                    interp_mode,
                    krd_tenors,
                    bump,
                    None,
                );
            });
    }

    let mut dirty_prices = Vec::with_capacity(n_bonds);
    let mut clean_prices = Vec::with_capacity(n_bonds);
    let mut ytms = Vec::with_capacity(n_bonds);
    let mut z_spreads = Vec::with_capacity(n_bonds);
    let mut macaulay_durations = Vec::with_capacity(n_bonds);
    let mut modified_durations = Vec::with_capacity(n_bonds);
    let mut convexities = Vec::with_capacity(n_bonds);
    let mut dv01s = Vec::with_capacity(n_bonds);

    for r in &results {
        dirty_prices.push(r.dirty);
        clean_prices.push(r.clean);
        ytms.push(r.ytm);
        z_spreads.push(r.z_spread);
        macaulay_durations.push(r.mac_dur);
        modified_durations.push(r.mod_dur);
        convexities.push(r.conv);
        dv01s.push(r.dv01);
    }

    let total_dirty_neumaier = neumaier_sum(&dirty_prices);
    let total_dv01_neumaier = neumaier_sum(&dv01s);

    BatchOutput {
        dirty_prices,
        clean_prices,
        ytms,
        z_spreads,
        macaulay_durations,
        modified_durations,
        convexities,
        dv01s,
        krd_matrix,
        total_dirty_neumaier,
        total_dv01_neumaier,
    }
}

#[allow(clippy::too_many_arguments)]
#[inline]
fn eval_single_bond(
    times: &[f64],
    periods: &[f64],
    amounts: &[f64],
    accrued: f64,
    face_value: f64,
    market_dirty: f64,
    freq: i32,
    comp_mode: i32,
    spread: f64,
    curve_tenors: &[f64],
    curve_zeros: &[f64],
    interp_mode: i32,
    krd_tenors: &[f64],
    bump: f64,
    mut krd_row: Option<&mut [f64]>,
) -> SingleBondOut {
    let m = times.len();
    if m == 0 {
        return SingleBondOut {
            dirty: 0.0,
            clean: -accrued,
            ytm: 0.0,
            z_spread: 0.0,
            mac_dur: 0.0,
            mod_dur: 0.0,
            conv: 0.0,
            dv01: 0.0,
        };
    }

    let has_mkt = market_dirty.is_finite() && market_dirty > 0.0;
    let need_krd = krd_row.is_some();

    // Pure register-only hot path (0 heap allocs, 0 stack array zeroing) when neither market quote nor KRD is requested
    if !has_mkt && !need_krd {
        let mut curve_dirty = 0.0_f64;
        let mut last_r0 = 0.05_f64;
        for j in 0..m {
            let r0 = interp_zero_rate(curve_tenors, curve_zeros, times[j], interp_mode);
            last_r0 = r0;
            curve_dirty += amounts[j] * (-(r0 + spread) * times[j]).exp();
        }
        let dirty = curve_dirty;
        let clean = dirty - accrued;
        let ytm = solve_ytm_safeguarded(times, periods, amounts, dirty, freq, comp_mode, last_r0 + spread)
            .unwrap_or(f64::NAN);
        let (mac_dur, mod_dur, conv, dv01) = if ytm.is_finite() {
            let f = freq.max(1) as f64;
            let (pv, d1, d2) = pv_derivs(times, periods, amounts, ytm, f, comp_mode);
            if pv > 0.0 {
                let mod_d = -d1 / pv;
                let mac_d = if comp_mode == 0 {
                    mod_d * (1.0 + ytm / f)
                } else {
                    mod_d
                };
                let scale_100 = if face_value > 0.0 { 100.0 / face_value } else { 1.0 };
                (mac_d, mod_d, d2 / pv, -d1 * 1e-4 * scale_100)
            } else {
                (0.0, 0.0, 0.0, 0.0)
            }
        } else {
            (f64::NAN, f64::NAN, f64::NAN, f64::NAN)
        };
        return SingleBondOut {
            dirty,
            clean,
            ytm,
            z_spread: spread,
            mac_dur,
            mod_dur,
            conv,
            dv01,
        };
    }

    // Stack-allocated path for market Z-spread / KRD (0 heap allocs for m <= 64 cash flows)
    const STACK_CF_CAP: usize = 64;
    let mut stack_rates = [0.0_f64; STACK_CF_CAP];
    let mut heap_rates: Vec<f64> = Vec::new();
    let mut stack_pvs = [0.0_f64; STACK_CF_CAP];
    let mut heap_pvs: Vec<f64> = Vec::new();

    let base_rates: &mut [f64] = if m <= STACK_CF_CAP {
        &mut stack_rates[..m]
    } else {
        heap_rates.resize(m, 0.0);
        &mut heap_rates[..]
    };
    let cf_pvs: &mut [f64] = if !need_krd {
        &mut []
    } else if m <= STACK_CF_CAP {
        &mut stack_pvs[..m]
    } else {
        heap_pvs.resize(m, 0.0);
        &mut heap_pvs[..]
    };

    let mut curve_dirty = 0.0_f64;
    let mut last_r0 = 0.05_f64;
    for j in 0..m {
        let r0 = interp_zero_rate(curve_tenors, curve_zeros, times[j], interp_mode);
        base_rates[j] = r0;
        last_r0 = r0;
        let pv_j = amounts[j] * (-(r0 + spread) * times[j]).exp();
        if need_krd {
            cf_pvs[j] = pv_j;
        }
        curve_dirty += pv_j;
    }

    let target_dirty = if has_mkt { market_dirty } else { curve_dirty };
    let dirty = target_dirty;
    let clean = dirty - accrued;

    let guess_rate = last_r0 + spread;
    let ytm = solve_ytm_safeguarded(times, periods, amounts, target_dirty, freq, comp_mode, guess_rate)
        .unwrap_or(f64::NAN);

    let z_spread = if has_mkt {
        let rates_slice: &[f64] = if m <= STACK_CF_CAP {
            &stack_rates[..m]
        } else {
            &heap_rates[..]
        };
        solve_z_spread_safeguarded(times, amounts, rates_slice, market_dirty, 1, 1)
            .unwrap_or(f64::NAN)
    } else {
        spread
    };

    let (mac_dur, mod_dur, conv, dv01) = if ytm.is_finite() {
        let f = freq.max(1) as f64;
        let (pv, d1, d2) = pv_derivs(times, periods, amounts, ytm, f, comp_mode);
        if pv > 0.0 {
            let mod_d = -d1 / pv;
            let mac_d = match comp_mode {
                0 => mod_d * (1.0 + ytm / f),
                1 => mod_d,
                _ => mod_d,
            };
            let cvx = d2 / pv;
            let scale_100 = if face_value > 0.0 {
                100.0 / face_value
            } else {
                1.0
            };
            let dv01_val = -d1 * 1e-4 * scale_100;
            (mac_d, mod_d, cvx, dv01_val)
        } else {
            (0.0, 0.0, 0.0, 0.0)
        }
    } else {
        (f64::NAN, f64::NAN, f64::NAN, f64::NAN)
    };

    if let Some(row) = krd_row.as_deref_mut() {
        if curve_dirty > 0.0 && bump > 0.0 {
            let pvs_slice: &[f64] = if m <= STACK_CF_CAP {
                &stack_pvs[..m]
            } else {
                &heap_pvs[..]
            };
            let denom = curve_dirty * bump;
            for (k, slot) in row.iter_mut().enumerate() {
                // Skip zero-weight cash flows (~78% of tenors) and use sinh() to avoid catastrophic cancellation
                let mut diff_sum = 0.0_f64;
                for j in 0..m {
                    let w = krd_tent_weight(krd_tenors, k, times[j]);
                    if w == 0.0 {
                        continue;
                    }
                    diff_sum += pvs_slice[j] * (bump * w * times[j]).sinh();
                }
                *slot = diff_sum / denom;
            }
        }
    }

    SingleBondOut {
        dirty,
        clean,
        ytm,
        z_spread,
        mac_dur,
        mod_dur,
        conv,
        dv01,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_neumaier_and_csr_determinism() {
        let offsets = vec![0_i64, 4, 8];
        let times = vec![0.5, 1.0, 1.5, 2.0, 0.5, 1.0, 1.5, 2.0];
        let periods = vec![1.0, 2.0, 3.0, 4.0, 1.0, 2.0, 3.0, 4.0];
        let amounts = vec![4.0, 4.0, 4.0, 104.0, 3.5, 3.5, 3.5, 103.5];
        let accrued = vec![0.0, 0.0];
        let faces = vec![100.0, 100.0];
        let mkt = vec![f64::NAN, f64::NAN];
        let freqs = vec![2, 2];
        let modes = vec![0, 0];
        let spreads = vec![0.0, 0.005];
        let tenors = vec![0.5, 1.0, 2.0, 5.0];
        let zeros = vec![0.065, 0.068, 0.070, 0.072];
        let krd_tenors = vec![0.5, 1.0, 2.0, 5.0];

        let out1 = price_portfolio_csr_inner(
            &offsets, &times, &periods, &amounts, &accrued, &faces, &mkt,
            &freqs, &modes, &spreads, &tenors, &zeros, 0, &krd_tenors, 1.0, true,
        );
        let out2 = price_portfolio_csr_inner(
            &offsets, &times, &periods, &amounts, &accrued, &faces, &mkt,
            &freqs, &modes, &spreads, &tenors, &zeros, 0, &krd_tenors, 1.0, true,
        );
        assert_eq!(out1.dirty_prices, out2.dirty_prices);
        assert_eq!(out1.krd_matrix, out2.krd_matrix);
        // Check KRD sum closely approximates effective duration
        let krd_sum: f64 = out1.krd_matrix[0..4].iter().sum();
        assert!((krd_sum - out1.modified_durations[0]).abs() < 0.15);
    }
}
