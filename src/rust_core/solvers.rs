/// Safeguarded Halley-Newton + Brent/Bisection solvers for YTM and Z-Spread.

/// Evaluates present value, 1st derivative, and 2nd derivative wrt yield `y`.
#[inline]
pub fn pv_derivs(
    cf_times: &[f64],
    cf_comp_periods: &[f64],
    cf_amounts: &[f64],
    y: f64,
    freq: f64,
    comp_mode: i32,
) -> (f64, f64, f64) {
    let mut pv = 0.0_f64;
    let mut d1 = 0.0_f64;
    let mut d2 = 0.0_f64;

    match comp_mode {
        // 0: Periodic compounding
        0 => {
            let base = 1.0 + y / freq;
            if base <= 0.0 {
                return (f64::NAN, f64::NAN, f64::NAN);
            }
            let inv_base = 1.0 / base;
            let inv_f = 1.0 / freq;
            let inv_f2 = inv_f * inv_f;
            for i in 0..cf_amounts.len() {
                let cf = cf_amounts[i];
                if cf == 0.0 {
                    continue;
                }
                let m = cf_comp_periods[i];
                let df = base.powf(-m);
                let term = cf * df;
                pv += term;
                let term_b = term * inv_base;
                d1 -= m * inv_f * term_b;
                d2 += m * (m + 1.0) * inv_f2 * term_b * inv_base;
            }
        }
        // 1: Continuous compounding
        1 => {
            for i in 0..cf_amounts.len() {
                let cf = cf_amounts[i];
                if cf == 0.0 {
                    continue;
                }
                let t = cf_times[i];
                let term = cf * (-y * t).exp();
                pv += term;
                d1 -= t * term;
                d2 += t * t * term;
            }
        }
        // 2: Simple compounding
        _ => {
            for i in 0..cf_amounts.len() {
                let cf = cf_amounts[i];
                if cf == 0.0 {
                    continue;
                }
                let t = cf_times[i];
                let denom = 1.0 + y * t;
                if denom <= 0.0 {
                    return (f64::NAN, f64::NAN, f64::NAN);
                }
                let inv = 1.0 / denom;
                let term = cf * inv;
                pv += term;
                d1 -= term * t * inv;
                d2 += 2.0 * term * t * t * inv * inv;
            }
        }
    }
    (pv, d1, d2)
}

/// Safeguarded Halley-Newton solver with dynamic bracketing & bisection fallback.
/// Converges monotonically for yields in `[-0.95*f, +10.0]` without overshoot into poles.
pub fn solve_ytm_safeguarded(
    cf_times: &[f64],
    cf_comp_periods: &[f64],
    cf_amounts: &[f64],
    target_dirty: f64,
    freq: i32,
    comp_mode: i32,
    initial_guess: f64,
) -> Option<f64> {
    if cf_amounts.is_empty() || !target_dirty.is_finite() || target_dirty <= 0.0 {
        return None;
    }
    let f = freq.max(1) as f64;
    let domain_floor = match comp_mode {
        0 => -f + 1e-6,
        1 => -5.0,
        _ => {
            let max_t = cf_times.iter().copied().fold(0.0_f64, f64::max).max(1e-6);
            -1.0 / max_t + 1e-6
        }
    };

    let eval_f = |y: f64| -> (f64, f64, f64) {
        let (pv, d1, d2) = pv_derivs(cf_times, cf_comp_periods, cf_amounts, y, f, comp_mode);
        (pv - target_dirty, d1, d2)
    };

    let mut lo = (domain_floor + 1e-4).max(-0.50);
    let mut hi = 0.50_f64;

    let (mut flo, _, _) = eval_f(lo);
    let mut guard = 0;
    while flo.is_finite() && flo < 0.0 && guard < 24 {
        let next_lo = 0.5 * (lo + domain_floor);
        if (next_lo - lo).abs() < 1e-12 {
            break;
        }
        lo = next_lo;
        flo = eval_f(lo).0;
        guard += 1;
    }

    let (mut fhi, _, _) = eval_f(hi);
    guard = 0;
    while fhi.is_finite() && fhi > 0.0 && guard < 24 {
        hi = (hi * 2.0).max(hi + 0.5);
        fhi = eval_f(hi).0;
        guard += 1;
        if hi > 50.0 {
            break;
        }
    }

    if !flo.is_finite() || !fhi.is_finite() || flo * fhi > 0.0 {
        return None;
    }
    if flo.abs() < 1e-13 {
        return Some(lo);
    }
    if fhi.abs() < 1e-13 {
        return Some(hi);
    }

    let tol = 1e-12 * target_dirty.abs().max(1.0);
    let mut y = initial_guess.clamp(lo + 1e-6, hi - 1e-6);
    if !y.is_finite() {
        y = 0.5 * (lo + hi);
    }
    let mut prev_step = (hi - lo).abs();

    for _ in 0..80 {
        let (fx, d1, d2) = eval_f(y);
        if !fx.is_finite() {
            y = 0.5 * (lo + hi);
            continue;
        }
        if fx.abs() <= tol || (hi - lo).abs() <= 1e-13 {
            return Some(y);
        }

        // Maintain strict sign bracket [lo, hi] where flo > 0 > fhi
        if fx > 0.0 {
            lo = y;
        } else {
            hi = y;
        }

        // Propose Halley cubic step (falling back to Newton if denominator ill-conditioned)
        let mut step_valid = false;
        let mut next_y = 0.5 * (lo + hi);

        if d1.abs() > 1e-16 {
            let halley_denom = 2.0 * d1 * d1 - fx * d2;
            let raw_step = if halley_denom.abs() > 1e-16 {
                (2.0 * fx * d1) / halley_denom
            } else {
                fx / d1
            };
            let cand = y - raw_step;
            if cand > lo && cand < hi && raw_step.abs() < 0.75 * prev_step {
                next_y = cand;
                prev_step = raw_step.abs();
                step_valid = true;
            }
        }

        if !step_valid {
            next_y = 0.5 * (lo + hi);
            prev_step = (hi - lo).abs();
        }
        y = next_y;
    }

    Some(0.5 * (lo + hi))
}

/// Evaluates curve PV + Z-spread derivatives.
#[inline]
fn z_pv_derivs(
    cf_times: &[f64],
    cf_amounts: &[f64],
    base_zero_rates: &[f64],
    z: f64,
    freq: f64,
    comp_mode: i32,
) -> (f64, f64, f64) {
    let mut pv = 0.0;
    let mut d1 = 0.0;
    let mut d2 = 0.0;

    match comp_mode {
        // Continuous Z-spread (standard): DF(t) = exp(-(r(t) + z) * t)
        1 => {
            for i in 0..cf_amounts.len() {
                let cf = cf_amounts[i];
                if cf == 0.0 {
                    continue;
                }
                let t = cf_times[i];
                let term = cf * (-(base_zero_rates[i] + z) * t).exp();
                pv += term;
                d1 -= t * term;
                d2 += t * t * term;
            }
        }
        // Periodic Z-spread: DF(t) = (1 + (r(t) + z)/f)^(-t*f)
        _ => {
            let inv_f = 1.0 / freq;
            let inv_f2 = inv_f * inv_f;
            for i in 0..cf_amounts.len() {
                let cf = cf_amounts[i];
                if cf == 0.0 {
                    continue;
                }
                let t = cf_times[i];
                let r_eff = base_zero_rates[i] + z;
                let base = 1.0 + r_eff * inv_f;
                if base <= 0.0 {
                    return (f64::NAN, f64::NAN, f64::NAN);
                }
                let inv_base = 1.0 / base;
                let m = t * freq;
                let term = cf * base.powf(-m);
                pv += term;
                let term_b = term * inv_base;
                d1 -= m * inv_f * term_b;
                d2 += m * (m + 1.0) * inv_f2 * term_b * inv_base;
            }
        }
    }
    (pv, d1, d2)
}

/// Safeguarded Halley-Newton + Bisection solver for Z-spread (in decimal, e.g. 0.01 = 100 bps).
pub fn solve_z_spread_safeguarded(
    cf_times: &[f64],
    cf_amounts: &[f64],
    base_zero_rates: &[f64],
    target_dirty: f64,
    freq: i32,
    comp_mode: i32,
) -> Option<f64> {
    if cf_amounts.is_empty() || !target_dirty.is_finite() || target_dirty <= 0.0 {
        return None;
    }
    let f = freq.max(1) as f64;
    let min_r = base_zero_rates.iter().copied().fold(f64::INFINITY, f64::min);
    let domain_floor = if comp_mode == 1 { -5.0 } else { -f - min_r + 1e-5 };

    let eval_f = |z: f64| -> (f64, f64, f64) {
        let (pv, d1, d2) = z_pv_derivs(cf_times, cf_amounts, base_zero_rates, z, f, comp_mode);
        (pv - target_dirty, d1, d2)
    };

    let mut lo = (domain_floor + 1e-4).max(-0.30);
    let mut hi = 0.50_f64;

    let mut flo = eval_f(lo).0;
    let mut guard = 0;
    while flo.is_finite() && flo < 0.0 && guard < 24 {
        let next_lo = 0.5 * (lo + domain_floor);
        if (next_lo - lo).abs() < 1e-12 {
            break;
        }
        lo = next_lo;
        flo = eval_f(lo).0;
        guard += 1;
    }

    let mut fhi = eval_f(hi).0;
    guard = 0;
    while fhi.is_finite() && fhi > 0.0 && guard < 24 {
        hi = (hi * 2.0).max(hi + 0.5);
        fhi = eval_f(hi).0;
        guard += 1;
        if hi > 50.0 {
            break;
        }
    }

    if !flo.is_finite() || !fhi.is_finite() || flo * fhi > 0.0 {
        return None;
    }

    let tol = 1e-12 * target_dirty.abs().max(1.0);
    let mut z = 0.0_f64.clamp(lo + 1e-6, hi - 1e-6);
    let mut prev_step = (hi - lo).abs();

    for _ in 0..80 {
        let (fx, d1, d2) = eval_f(z);
        if !fx.is_finite() {
            z = 0.5 * (lo + hi);
            continue;
        }
        if fx.abs() <= tol || (hi - lo).abs() <= 1e-13 {
            return Some(z);
        }
        if fx > 0.0 {
            lo = z;
        } else {
            hi = z;
        }

        let mut step_valid = false;
        let mut next_z = 0.5 * (lo + hi);

        if d1.abs() > 1e-16 {
            let halley_denom = 2.0 * d1 * d1 - fx * d2;
            let raw_step = if halley_denom.abs() > 1e-16 {
                (2.0 * fx * d1) / halley_denom
            } else {
                fx / d1
            };
            let cand = z - raw_step;
            if cand > lo && cand < hi && raw_step.abs() < 0.75 * prev_step {
                next_z = cand;
                prev_step = raw_step.abs();
                step_valid = true;
            }
        }

        if !step_valid {
            next_z = 0.5 * (lo + hi);
            prev_step = (hi - lo).abs();
        }
        z = next_z;
    }

    Some(0.5 * (lo + hi))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_distressed_and_negative_yield_roundtrip() {
        let times = vec![0.5, 1.0, 1.5, 2.0, 2.5, 3.0];
        let periods = vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
        let cfs = vec![3.5, 3.5, 3.5, 3.5, 3.5, 103.5];

        for target_y in [-0.045_f64, 0.0, 0.075, 0.45, 1.25] {
            let (pv, _, _) = pv_derivs(&times, &periods, &cfs, target_y, 2.0, 0);
            let solved = solve_ytm_safeguarded(&times, &periods, &cfs, pv, 2, 0, 0.05).unwrap();
            assert!((solved - target_y).abs() < 1e-11, "Failed for y={target_y}, got {solved}");
        }
    }
}
