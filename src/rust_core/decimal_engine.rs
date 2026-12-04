use rust_decimal::prelude::*;
use rust_decimal::Decimal;
use rust_decimal::MathematicalOps;
use std::str::FromStr;

/// Exact 128-bit fixed-point Decimal bond pricing output.
#[derive(Debug, Clone)]
pub struct DecimalPriceResult {
    pub dirty_price: Decimal,
    pub clean_price: Decimal,
    pub accrued_interest: Decimal,
    pub settlement_proceeds: Decimal,
}

#[inline]
fn parse_dec(s: &str) -> Result<Decimal, String> {
    Decimal::from_str(s.trim()).map_err(|e| format!("Invalid decimal '{s}': {e}"))
}

/// Computes exact 128-bit Decimal Dirty, Clean, Accrued, and Settlement Proceeds.
///
/// `cf_times_years`: time in years from settlement for Continuous/Simple discounting.
/// `cf_comp_periods`: exact compounding periods `(tau_years * freq)` for Periodic discounting.
/// `compounding_mode`: `0 = Periodic(freq)`, `1 = Continuous`, `2 = Simple`.
pub fn price_bond_decimal(
    cf_times_years: &[String],
    cf_comp_periods: &[String],
    cf_amounts: &[String],
    ytm_str: &str,
    freq: u32,
    compounding_mode: u8,
    accrued_str: &str,
    face_value_str: &str,
    notional_str: &str,
    price_scale: u32,
    cash_scale: u32,
) -> Result<DecimalPriceResult, String> {
    let n = cf_amounts.len();
    if cf_times_years.len() != n || cf_comp_periods.len() != n {
        return Err("Mismatched cash-flow array lengths in decimal engine".to_string());
    }

    let ytm = parse_dec(ytm_str)?;
    let accrued = parse_dec(accrued_str)?;
    let face_value = parse_dec(face_value_str)?;
    let notional = parse_dec(notional_str)?;

    if face_value <= Decimal::ZERO {
        return Err("face_value must be strictly positive".to_string());
    }

    let freq_dec = Decimal::from(freq.max(1));
    let periodic_base = Decimal::ONE + (ytm / freq_dec);
    if compounding_mode == 0 && periodic_base <= Decimal::ZERO {
        return Err("Periodic discount base (1 + ytm/freq) must be positive".to_string());
    }

    let mut dirty = Decimal::ZERO;

    for i in 0..n {
        let cf = parse_dec(&cf_amounts[i])?;
        if cf.is_zero() {
            continue;
        }
        let df = match compounding_mode {
            // Periodic
            0 => {
                let m = parse_dec(&cf_comp_periods[i])?;
                if m.is_zero() || ytm.is_zero() {
                    Decimal::ONE
                } else if m.fract().is_zero() {
                    if let Some(m_i64) = m.to_i64() {
                        if m_i64 >= 0 {
                            let denom = periodic_base.powi(m_i64);
                            Decimal::ONE / denom
                        } else {
                            periodic_base.powi(-m_i64)
                        }
                    } else {
                        periodic_base.powd(-m)
                    }
                } else {
                    periodic_base.powd(-m)
                }
            }
            // Continuous: exp(-y * t)
            1 => {
                let t = parse_dec(&cf_times_years[i])?;
                if t.is_zero() || ytm.is_zero() {
                    Decimal::ONE
                } else {
                    (-ytm * t).exp()
                }
            }
            // Simple: 1 / (1 + y * t)
            2 => {
                let t = parse_dec(&cf_times_years[i])?;
                let denom = Decimal::ONE + ytm * t;
                if denom <= Decimal::ZERO {
                    return Err("Simple discount denominator <= 0".to_string());
                }
                Decimal::ONE / denom
            }
            other => return Err(format!("Unsupported compounding_mode: {other}")),
        };
        dirty += cf * df;
    }

    let dirty_rounded = dirty.round_dp_with_strategy(
        price_scale,
        RoundingStrategy::MidpointNearestEven,
    );
    let accrued_rounded = accrued.round_dp_with_strategy(
        price_scale,
        RoundingStrategy::MidpointNearestEven,
    );
    // Guarantee exact settlement accounting identity Dirty == Clean + Accrued
    let clean_rounded = dirty_rounded - accrued_rounded;
    let proceeds = ((dirty_rounded / face_value) * notional).round_dp_with_strategy(
        cash_scale,
        RoundingStrategy::MidpointNearestEven,
    );

    Ok(DecimalPriceResult {
        dirty_price: dirty_rounded,
        clean_price: clean_rounded,
        accrued_interest: accrued_rounded,
        settlement_proceeds: proceeds,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_par_bond_exact_decimal() {
        // 8% semi-annual bond at 8% YTM on coupon date -> exact 100.000000
        let times = vec!["0.5", "1.0", "1.5", "2.0"]
            .into_iter().map(String::from).collect::<Vec<_>>();
        let periods = vec!["1", "2", "3", "4"]
            .into_iter().map(String::from).collect::<Vec<_>>();
        let cfs = vec!["4", "4", "4", "104"]
            .into_iter().map(String::from).collect::<Vec<_>>();

        let res = price_bond_decimal(
            &times, &periods, &cfs,
            "0.08", 2, 0, "0", "100", "10000000", 8, 2
        ).unwrap();
        assert_eq!(res.dirty_price, Decimal::from(100));
        assert_eq!(res.clean_price, Decimal::from(100));
        assert_eq!(res.dirty_price, res.clean_price + res.accrued_interest);
        assert_eq!(res.settlement_proceeds, Decimal::from(10000000));
    }
}
