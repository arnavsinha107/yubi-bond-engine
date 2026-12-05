pub mod csr_batch;
pub mod day_count;
pub mod decimal_engine;
pub mod oas_lattice;
pub mod solvers;

use numpy::{PyArray1, PyArray2, PyArrayMethods, PyReadonlyArray1};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

use crate::csr_batch::price_portfolio_csr_inner;
use crate::day_count::{year_fraction_decimal, year_fraction_f64, DayCount};
use crate::decimal_engine::price_bond_decimal;
use crate::oas_lattice::evaluate_embedded_option_bond;
use crate::solvers::{solve_ytm_safeguarded, solve_z_spread_safeguarded};

#[pyfunction]
fn engine_version() -> &'static str {
    env!("CARGO_PKG_VERSION")
}

#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn day_count_fraction(
    convention_code: u8,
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
) -> PyResult<f64> {
    let conv = DayCount::from_code(convention_code)
        .ok_or_else(|| PyValueError::new_err(format!("Unknown day-count code: {convention_code}")))?;
    Ok(year_fraction_f64(
        conv, y1, m1, d1, y2, m2, d2, ref_y1, ref_m1, ref_d1, ref_y2, ref_m2, ref_d2, freq,
    ))
}

#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn day_count_fraction_decimal(
    convention_code: u8,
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
) -> PyResult<String> {
    let conv = DayCount::from_code(convention_code)
        .ok_or_else(|| PyValueError::new_err(format!("Unknown day-count code: {convention_code}")))?;
    let dec = year_fraction_decimal(
        conv,
        y1,
        m1,
        d1,
        y2,
        m2,
        d2,
        ref_y1,
        ref_m1,
        ref_d1,
        ref_y2,
        ref_m2,
        ref_d2,
        freq,
    );
    Ok(dec.to_string())
}

#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn price_bond_decimal_exact(
    cf_times_years: Vec<String>,
    cf_comp_periods: Vec<String>,
    cf_amounts: Vec<String>,
    ytm_str: &str,
    freq: u32,
    compounding_mode: u8,
    accrued_str: &str,
    face_value_str: &str,
    notional_str: &str,
    price_scale: u32,
    cash_scale: u32,
) -> PyResult<(String, String, String, String)> {
    let res = price_bond_decimal(
        &cf_times_years,
        &cf_comp_periods,
        &cf_amounts,
        ytm_str,
        freq,
        compounding_mode,
        accrued_str,
        face_value_str,
        notional_str,
        price_scale,
        cash_scale,
    )
    .map_err(PyValueError::new_err)?;
    Ok((
        res.dirty_price.to_string(),
        res.clean_price.to_string(),
        res.accrued_interest.to_string(),
        res.settlement_proceeds.to_string(),
    ))
}

#[pyfunction]
fn solve_ytm(
    cf_times: PyReadonlyArray1<f64>,
    cf_comp_periods: PyReadonlyArray1<f64>,
    cf_amounts: PyReadonlyArray1<f64>,
    target_dirty: f64,
    freq: i32,
    compounding_mode: i32,
    initial_guess: f64,
) -> PyResult<f64> {
    let t = cf_times.as_slice()?;
    let p = cf_comp_periods.as_slice()?;
    let a = cf_amounts.as_slice()?;
    if t.len() != a.len() || p.len() != a.len() {
        return Err(PyValueError::new_err(
            "cf_times, cf_comp_periods, and cf_amounts must have identical length",
        ));
    }
    solve_ytm_safeguarded(t, p, a, target_dirty, freq, compounding_mode, initial_guess)
        .ok_or_else(|| PyValueError::new_err("YTM solver failed to bracket target dirty price"))
}

#[pyfunction]
fn solve_z_spread(
    cf_times: PyReadonlyArray1<f64>,
    cf_amounts: PyReadonlyArray1<f64>,
    base_zero_rates: PyReadonlyArray1<f64>,
    target_dirty: f64,
    freq: i32,
    compounding_mode: i32,
) -> PyResult<f64> {
    let t = cf_times.as_slice()?;
    let a = cf_amounts.as_slice()?;
    let r = base_zero_rates.as_slice()?;
    if t.len() != a.len() || r.len() != a.len() {
        return Err(PyValueError::new_err(
            "cf_times, cf_amounts, and base_zero_rates must have identical length",
        ));
    }
    solve_z_spread_safeguarded(t, a, r, target_dirty, freq, compounding_mode)
        .ok_or_else(|| PyValueError::new_err("Z-spread solver failed to bracket target dirty price"))
}

#[pyfunction]
#[allow(clippy::too_many_arguments, clippy::type_complexity)]
fn price_portfolio_csr<'py>(
    py: Python<'py>,
    offsets: PyReadonlyArray1<'py, i64>,
    cf_times: PyReadonlyArray1<'py, f64>,
    cf_comp_periods: PyReadonlyArray1<'py, f64>,
    cf_amounts: PyReadonlyArray1<'py, f64>,
    accrued_interests: PyReadonlyArray1<'py, f64>,
    face_values: PyReadonlyArray1<'py, f64>,
    market_dirty_prices: PyReadonlyArray1<'py, f64>,
    frequencies: PyReadonlyArray1<'py, i32>,
    compounding_modes: PyReadonlyArray1<'py, i32>,
    credit_spreads: PyReadonlyArray1<'py, f64>,
    curve_tenors: PyReadonlyArray1<'py, f64>,
    curve_zeros: PyReadonlyArray1<'py, f64>,
    interp_mode: i32,
    krd_tenors: PyReadonlyArray1<'py, f64>,
    krd_bump_bps: f64,
    compute_krd: bool,
) -> PyResult<(
    Bound<'py, PyArray1<f64>>,
    Bound<'py, PyArray1<f64>>,
    Bound<'py, PyArray1<f64>>,
    Bound<'py, PyArray1<f64>>,
    Bound<'py, PyArray1<f64>>,
    Bound<'py, PyArray1<f64>>,
    Bound<'py, PyArray1<f64>>,
    Bound<'py, PyArray1<f64>>,
    Bound<'py, PyArray2<f64>>,
    f64,
    f64,
)> {
    let offs = offsets.as_slice()?;
    let times = cf_times.as_slice()?;
    let periods = cf_comp_periods.as_slice()?;
    let amounts = cf_amounts.as_slice()?;
    let accrued = accrued_interests.as_slice()?;
    let faces = face_values.as_slice()?;
    let mkt = market_dirty_prices.as_slice()?;
    let freqs = frequencies.as_slice()?;
    let modes = compounding_modes.as_slice()?;
    let spreads = credit_spreads.as_slice()?;
    let tenors = curve_tenors.as_slice()?;
    let zeros = curve_zeros.as_slice()?;
    let krds = krd_tenors.as_slice()?;

    let n_bonds = accrued.len();
    if offs.len() != n_bonds + 1 {
        return Err(PyValueError::new_err("offsets length must equal n_bonds + 1"));
    }
    if faces.len() != n_bonds
        || mkt.len() != n_bonds
        || freqs.len() != n_bonds
        || modes.len() != n_bonds
        || spreads.len() != n_bonds
    {
        return Err(PyValueError::new_err("Per-bond input arrays must have identical length"));
    }
    let total_cfs = amounts.len();
    if times.len() != total_cfs || periods.len() != total_cfs {
        return Err(PyValueError::new_err("Cash-flow arrays must have identical length"));
    }
    if tenors.len() != zeros.len() {
        return Err(PyValueError::new_err(
            "curve_tenors and curve_zeros must have identical length",
        ));
    }
    // Validate CSR offsets are non-negative, non-decreasing, and in bounds before rayon parallel dispatch
    if offs[0] < 0 {
        return Err(PyValueError::new_err("CSR offsets must be non-negative"));
    }
    for i in 0..n_bonds {
        if offs[i + 1] < offs[i] || (offs[i + 1] as usize) > total_cfs {
            return Err(PyValueError::new_err(
                "CSR offsets must be monotonic and within cash-flow buffer bounds",
            ));
        }
    }

    let out = py.allow_threads(|| {
        price_portfolio_csr_inner(
            offs,
            times,
            periods,
            amounts,
            accrued,
            faces,
            mkt,
            freqs,
            modes,
            spreads,
            tenors,
            zeros,
            interp_mode,
            krds,
            krd_bump_bps,
            compute_krd,
        )
    });

    let k_len = krds.len();
    let krd_arr = if compute_krd && k_len > 0 {
        PyArray1::from_vec(py, out.krd_matrix)
            .reshape([n_bonds, k_len])?
    } else {
        PyArray2::zeros(py, [n_bonds, 0], false)
    };

    Ok((
        PyArray1::from_vec(py, out.dirty_prices),
        PyArray1::from_vec(py, out.clean_prices),
        PyArray1::from_vec(py, out.ytms),
        PyArray1::from_vec(py, out.z_spreads),
        PyArray1::from_vec(py, out.macaulay_durations),
        PyArray1::from_vec(py, out.modified_durations),
        PyArray1::from_vec(py, out.convexities),
        PyArray1::from_vec(py, out.dv01s),
        krd_arr,
        out.total_dirty_neumaier,
        out.total_dv01_neumaier,
    ))
}

#[pyfunction]
#[pyo3(signature = (
    cf_times,
    cf_amounts,
    maturity_t,
    accrued_at_settlement,
    curve_tenors,
    curve_zeros,
    interp_mode,
    sigma,
    steps,
    credit_spread,
    market_clean_price,
    call_start_t,
    call_prices_t,
    call_strikes,
    put_start_t,
    put_prices_t,
    put_strikes
))]
#[allow(clippy::too_many_arguments)]
fn price_embedded_option_bond(
    cf_times: PyReadonlyArray1<f64>,
    cf_amounts: PyReadonlyArray1<f64>,
    maturity_t: f64,
    accrued_at_settlement: f64,
    curve_tenors: PyReadonlyArray1<f64>,
    curve_zeros: PyReadonlyArray1<f64>,
    interp_mode: i32,
    sigma: f64,
    steps: usize,
    credit_spread: f64,
    market_clean_price: Option<f64>,
    call_start_t: f64,
    call_prices_t: PyReadonlyArray1<f64>,
    call_strikes: PyReadonlyArray1<f64>,
    put_start_t: f64,
    put_prices_t: PyReadonlyArray1<f64>,
    put_strikes: PyReadonlyArray1<f64>,
) -> PyResult<(f64, f64, f64, f64, f64, f64, f64, f64)> {
    let t_s = cf_times.as_slice()?;
    let a_s = cf_amounts.as_slice()?;
    let ct_s = curve_tenors.as_slice()?;
    let cz_s = curve_zeros.as_slice()?;
    let calt_s = call_prices_t.as_slice()?;
    let calk_s = call_strikes.as_slice()?;
    let putt_s = put_prices_t.as_slice()?;
    let putk_s = put_strikes.as_slice()?;
    if t_s.len() != a_s.len() {
        return Err(PyValueError::new_err("cf_times and cf_amounts must have identical length"));
    }
    if ct_s.len() != cz_s.len() {
        return Err(PyValueError::new_err(
            "curve_tenors and curve_zeros must have identical length",
        ));
    }
    if calt_s.len() != calk_s.len() || putt_s.len() != putk_s.len() {
        return Err(PyValueError::new_err(
            "Option schedule times and strikes must have identical length",
        ));
    }
    let res = evaluate_embedded_option_bond(
        t_s,
        a_s,
        maturity_t,
        accrued_at_settlement,
        ct_s,
        cz_s,
        interp_mode,
        sigma,
        steps,
        credit_spread,
        market_clean_price,
        call_start_t,
        calt_s,
        calk_s,
        put_start_t,
        putt_s,
        putk_s,
    );
    Ok((
        res.option_dirty_price,
        res.option_clean_price,
        res.straight_dirty_price,
        res.straight_clean_price,
        res.embedded_option_value,
        res.effective_duration,
        res.effective_convexity,
        res.oas_bps,
    ))
}

#[pymodule]
fn _core(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(engine_version, m)?)?;
    m.add_function(wrap_pyfunction!(day_count_fraction, m)?)?;
    m.add_function(wrap_pyfunction!(day_count_fraction_decimal, m)?)?;
    m.add_function(wrap_pyfunction!(price_bond_decimal_exact, m)?)?;
    m.add_function(wrap_pyfunction!(solve_ytm, m)?)?;
    m.add_function(wrap_pyfunction!(solve_z_spread, m)?)?;
    m.add_function(wrap_pyfunction!(price_portfolio_csr, m)?)?;
    m.add_function(wrap_pyfunction!(price_embedded_option_bond, m)?)?;
    Ok(())
}
