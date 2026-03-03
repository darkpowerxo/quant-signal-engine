//! # Quant Signal Engine — Rust Core
//!
//! High-performance statistical methods for quantitative signal detection.
//! Exposes functionality to Python via PyO3.

pub mod cointegration;
pub mod hurst;
pub mod information;
pub mod ornstein_uhlenbeck;
pub mod rolling;

use pyo3::prelude::*;

/// Python module entry point.
#[pymodule]
fn quant_signal_engine(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(cointegration::adf_test_py, m)?)?;
    m.add_function(wrap_pyfunction!(cointegration::engle_granger_py, m)?)?;
    m.add_function(wrap_pyfunction!(ornstein_uhlenbeck::ou_mle_py, m)?)?;
    m.add_function(wrap_pyfunction!(ornstein_uhlenbeck::ou_half_life_py, m)?)?;
    m.add_function(wrap_pyfunction!(rolling::rolling_zscore_py, m)?)?;
    m.add_function(wrap_pyfunction!(rolling::rolling_mean_py, m)?)?;
    m.add_function(wrap_pyfunction!(rolling::rolling_std_py, m)?)?;
    m.add_function(wrap_pyfunction!(hurst::hurst_exponent_py, m)?)?;
    m.add_function(wrap_pyfunction!(information::mutual_information_py, m)?)?;
    Ok(())
}
