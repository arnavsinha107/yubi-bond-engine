use rust_decimal::Decimal;

/// Supported fixed-income day-count conventions.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum DayCount {
    ActActIsda = 0,
    ActActIcma = 1,
    ActActSebi = 2,
    Act365Fixed = 3,
    Act360 = 4,
    Thirty360Us = 5,
    ThirtyE360 = 6,
}

impl DayCount {
    pub fn from_code(code: u8) -> Option<Self> {
        match code {
            0 => Some(Self::ActActIsda),
            1 => Some(Self::ActActIcma),
            2 => Some(Self::ActActSebi),
            3 => Some(Self::Act365Fixed),
            4 => Some(Self::Act360),
            5 => Some(Self::Thirty360Us),
            6 => Some(Self::ThirtyE360),
            _ => None,
        }
    }
}

#[inline]
pub fn is_leap_year(year: i32) -> bool {
    (year % 4 == 0 && year % 100 != 0) || (year % 400 == 0)
}

#[inline]
pub fn days_in_month(year: i32, month: u8) -> u8 {
    match month {
        1 | 3 | 5 | 7 | 8 | 10 | 12 => 31,
        4 | 6 | 9 | 11 => 30,
        2 => {
            if is_leap_year(year) {
                29
            } else {
                28
            }
        }
        _ => 30,
    }
}

/// Exact proleptic Gregorian days since 1970-01-01 (Howard Hinnant algorithm).
#[inline]
pub fn days_from_civil(y: i32, m: u8, d: u8) -> i64 {
    let mut year = y as i64;
    let month = m as i64;
    let day = d as i64;
    if month <= 2 {
        year -= 1;
    }
    let era = if year >= 0 { year } else { year - 399 } / 400;
    let yoe = year - era * 400;
    let doy = (153 * (month + if month > 2 { -3 } else { 9 }) + 2) / 5 + day - 1;
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    era * 146097 + doe - 719468
}

/// Inverse of `days_from_civil`: returns `(year, month, day)`.
#[inline]
pub fn civil_from_days(z: i64) -> (i32, u8, u8) {
    let z = z + 719468;
    let era = if z >= 0 { z } else { z - 146096 } / 146097;
    let doe = z - era * 146097;
    let yoe = (doe - doe / 1460 + doe / 36524 - doe / 146096) / 365;
    let mut y = yoe + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = mp + if mp < 10 { 3 } else { -9 };
    if m <= 2 {
        y += 1;
    }
    (y as i32, m as u8, d as u8)
}

/// Checks if any Feb 29 falls inside `(start_serial, end_serial]` (inclusive of end_serial).
#[inline]
pub fn contains_feb29(start_serial: i64, end_serial: i64) -> bool {
    if end_serial <= start_serial {
        return false;
    }
    let (y1, _, _) = civil_from_days(start_serial);
    let (y2, _, _) = civil_from_days(end_serial);
    for y in y1..=y2 {
        if is_leap_year(y) {
            let feb29 = days_from_civil(y, 2, 29);
            if feb29 > start_serial && feb29 <= end_serial {
                return true;
            }
        }
    }
    false
}

/// Computes exact rational `(numerator, denominator)` or split ISDA terms for a day-count fraction.
pub fn year_fraction_f64(
    convention: DayCount,
    y1: i32,
    m1: u8,
    d1: u8,
    y2: i32,
    m2: u8,
    d2: u8,
    ref_y1: i32,
    ref_m1: u8,
    ref_d1: u8,
    ref_y2: i32,
    ref_m2: u8,
    ref_d2: u8,
    freq: u32,
) -> f64 {
    let s1 = days_from_civil(y1, m1, d1);
    let s2 = days_from_civil(y2, m2, d2);
    if s2 == s1 {
        return 0.0;
    }
    let sign = if s2 < s1 { -1.0 } else { 1.0 };
    let (ay1, am1, ad1, ay2, am2, ad2, as1, as2) = if s2 >= s1 {
        (y1, m1, d1, y2, m2, d2, s1, s2)
    } else {
        (y2, m2, d2, y1, m1, d1, s2, s1)
    };

    let val = match convention {
        DayCount::Act365Fixed => (as2 - as1) as f64 / 365.0,
        DayCount::Act360 => (as2 - as1) as f64 / 360.0,
        DayCount::ActActIsda => {
            if ay1 == ay2 {
                let denom = if is_leap_year(ay1) { 366.0 } else { 365.0 };
                (as2 - as1) as f64 / denom
            } else {
                let mut total = 0.0;
                let end_y1 = days_from_civil(ay1 + 1, 1, 1);
                let d_first = end_y1 - as1;
                total += d_first as f64 / if is_leap_year(ay1) { 366.0 } else { 365.0 };

                for y in (ay1 + 1)..ay2 {
                    total += 1.0; // full calendar year = 365/365 or 366/366 = 1.0
                    let _ = y;
                }

                let start_y2 = days_from_civil(ay2, 1, 1);
                let d_last = as2 - start_y2;
                total += d_last as f64 / if is_leap_year(ay2) { 366.0 } else { 365.0 };
                total
            }
        }
        DayCount::ActActIcma => {
            let f = freq.max(1) as f64;
            let rs1 = days_from_civil(ref_y1, ref_m1, ref_d1);
            let rs2 = days_from_civil(ref_y2, ref_m2, ref_d2);
            let ref_days = (rs2 - rs1).max(1) as f64;
            (as2 - as1) as f64 / (f * ref_days)
        }
        DayCount::ActActSebi => {
            // SEBI Master Circular rule: if Feb 29 falls inside the relevant annual/reference
            // window (ref_start, ref_end], denominator is 366 days across all frequencies.
            let rs1 = days_from_civil(ref_y1, ref_m1, ref_d1);
            let rs2 = days_from_civil(ref_y2, ref_m2, ref_d2);
            let has_leap = if rs2 > rs1 {
                contains_feb29(rs1, rs2)
            } else {
                contains_feb29(as1, as2)
            };
            let denom = if has_leap { 366.0 } else { 365.0 };
            (as2 - as1) as f64 / denom
        }
        DayCount::Thirty360Us => {
            let mut dd1 = ad1 as i64;
            let mut dd2 = ad2 as i64;
            let is_eom1 = am1 == 2 && ad1 == days_in_month(ay1, 2);
            let is_eom2 = am2 == 2 && ad2 == days_in_month(ay2, 2);
            if is_eom1 && is_eom2 {
                dd2 = 30;
            }
            if is_eom1 || dd1 == 31 {
                dd1 = 30;
            }
            if dd2 == 31 && dd1 == 30 {
                dd2 = 30;
            }
            let num = 360 * (ay2 as i64 - ay1 as i64)
                + 30 * (am2 as i64 - am1 as i64)
                + (dd2 - dd1);
            num as f64 / 360.0
        }
        DayCount::ThirtyE360 => {
            let dd1 = if ad1 == 31 { 30 } else { ad1 } as i64;
            let dd2 = if ad2 == 31 { 30 } else { ad2 } as i64;
            let num = 360 * (ay2 as i64 - ay1 as i64)
                + 30 * (am2 as i64 - am1 as i64)
                + (dd2 - dd1);
            num as f64 / 360.0
        }
    };

    sign * val
}

/// Exact 128-bit Decimal day-count fraction.
pub fn year_fraction_decimal(
    convention: DayCount,
    y1: i32,
    m1: u8,
    d1: u8,
    y2: i32,
    m2: u8,
    d2: u8,
    ref_y1: i32,
    ref_m1: u8,
    ref_d1: u8,
    ref_y2: i32,
    ref_m2: u8,
    ref_d2: u8,
    freq: u32,
) -> Decimal {
    let s1 = days_from_civil(y1, m1, d1);
    let s2 = days_from_civil(y2, m2, d2);
    if s2 == s1 {
        return Decimal::ZERO;
    }
    let sign = if s2 < s1 { -Decimal::ONE } else { Decimal::ONE };
    let (ay1, am1, ad1, ay2, am2, ad2, as1, as2) = if s2 >= s1 {
        (y1, m1, d1, y2, m2, d2, s1, s2)
    } else {
        (y2, m2, d2, y1, m1, d1, s2, s1)
    };

    let val = match convention {
        DayCount::Act365Fixed => Decimal::from(as2 - as1) / Decimal::from(365),
        DayCount::Act360 => Decimal::from(as2 - as1) / Decimal::from(360),
        DayCount::ActActIsda => {
            if ay1 == ay2 {
                let denom = if is_leap_year(ay1) { 366 } else { 365 };
                Decimal::from(as2 - as1) / Decimal::from(denom)
            } else {
                let mut total = Decimal::ZERO;
                let end_y1 = days_from_civil(ay1 + 1, 1, 1);
                let d_first = end_y1 - as1;
                total += Decimal::from(d_first)
                    / Decimal::from(if is_leap_year(ay1) { 366 } else { 365 });
                let full_years = (ay2 - ay1 - 1).max(0) as i64;
                total += Decimal::from(full_years);
                let start_y2 = days_from_civil(ay2, 1, 1);
                let d_last = as2 - start_y2;
                total += Decimal::from(d_last)
                    / Decimal::from(if is_leap_year(ay2) { 366 } else { 365 });
                total
            }
        }
        DayCount::ActActIcma => {
            let f = freq.max(1) as i64;
            let rs1 = days_from_civil(ref_y1, ref_m1, ref_d1);
            let rs2 = days_from_civil(ref_y2, ref_m2, ref_d2);
            let ref_days = (rs2 - rs1).max(1);
            Decimal::from(as2 - as1) / Decimal::from(f * ref_days)
        }
        DayCount::ActActSebi => {
            let rs1 = days_from_civil(ref_y1, ref_m1, ref_d1);
            let rs2 = days_from_civil(ref_y2, ref_m2, ref_d2);
            let has_leap = if rs2 > rs1 {
                contains_feb29(rs1, rs2)
            } else {
                contains_feb29(as1, as2)
            };
            let denom = if has_leap { 366 } else { 365 };
            Decimal::from(as2 - as1) / Decimal::from(denom)
        }
        DayCount::Thirty360Us => {
            let mut dd1 = ad1 as i64;
            let mut dd2 = ad2 as i64;
            let is_eom1 = am1 == 2 && ad1 == days_in_month(ay1, 2);
            let is_eom2 = am2 == 2 && ad2 == days_in_month(ay2, 2);
            if is_eom1 && is_eom2 {
                dd2 = 30;
            }
            if is_eom1 || dd1 == 31 {
                dd1 = 30;
            }
            if dd2 == 31 && dd1 == 30 {
                dd2 = 30;
            }
            let num = 360 * (ay2 as i64 - ay1 as i64)
                + 30 * (am2 as i64 - am1 as i64)
                + (dd2 - dd1);
            Decimal::from(num) / Decimal::from(360)
        }
        DayCount::ThirtyE360 => {
            let dd1 = if ad1 == 31 { 30 } else { ad1 } as i64;
            let dd2 = if ad2 == 31 { 30 } else { ad2 } as i64;
            let num = 360 * (ay2 as i64 - ay1 as i64)
                + 30 * (am2 as i64 - am1 as i64)
                + (dd2 - dd1);
            Decimal::from(num) / Decimal::from(360)
        }
    };

    sign * val
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_leap_and_century_years() {
        assert!(is_leap_year(2024));
        assert!(is_leap_year(2000));
        assert!(!is_leap_year(1900));
        assert!(!is_leap_year(2100));
        assert_eq!(days_in_month(2024, 2), 29);
        assert_eq!(days_in_month(2100, 2), 28);
    }

    #[test]
    fn test_sebi_vs_isda_leap_year() {
        // Semi-annual period 2023-10-15 -> 2024-04-15 (183 actual days, contains 2024-02-29)
        // SEBI uses 366 for the annual period containing Feb 29 -> 183 / 366 = 0.5 exact!
        let sebi = year_fraction_f64(
            DayCount::ActActSebi,
            2023, 10, 15,
            2024, 4, 15,
            2023, 10, 15,
            2024, 10, 15,
            2,
        );
        assert!((sebi - 0.5).abs() < 1e-15);

        // ISDA splits across 2023 (78/365) and 2024 (105/366)
        let isda = year_fraction_f64(
            DayCount::ActActIsda,
            2023, 10, 15,
            2024, 4, 15,
            2023, 10, 15,
            2024, 4, 15,
            2,
        );
        let expected_isda = 78.0 / 365.0 + 105.0 / 366.0;
        assert!((isda - expected_isda).abs() < 1e-15);
        assert!((sebi - isda).abs() > 1e-4);
    }

    #[test]
    fn test_icma_and_30e360() {
        // ICMA semi-annual full coupon period = exact 0.5
        let icma = year_fraction_f64(
            DayCount::ActActIcma,
            2024, 1, 15,
            2024, 7, 15,
            2024, 1, 15,
            2024, 7, 15,
            2,
        );
        assert!((icma - 0.5).abs() < 1e-15);

        // 30E/360: 2024-01-31 to 2024-07-31 -> 180/360 = 0.5
        let e360 = year_fraction_f64(
            DayCount::ThirtyE360,
            2024, 1, 31,
            2024, 7, 31,
            2024, 1, 31,
            2024, 7, 31,
            2,
        );
        assert!((e360 - 0.5).abs() < 1e-15);
    }
}
