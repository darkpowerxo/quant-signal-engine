//! Hurst exponent estimation via Rescaled Range (R/S) analysis.
//!
//! The Hurst exponent H characterizes the long-range dependence of a time series:
//!   - H < 0.5: Anti-persistent (mean-reverting) — ideal for stat-arb
//!   - H = 0.5: Random walk (no memory)
//!   - H > 0.5: Persistent (trending)
//!
//! Estimation uses the classical R/S method across multiple sub-period sizes,
//! then fits log(R/S) ~ H * log(n) via OLS.

use pyo3::prelude::*;

/// Compute the rescaled range R/S for a given sub-series.
fn rescaled_range(series: &[f64]) -> f64 {
    let n = series.len();
    if n < 2 {
        return 0.0;
    }

    let mean: f64 = series.iter().sum::<f64>() / n as f64;

    // Cumulative deviations from mean
    let mut cumdev = Vec::with_capacity(n);
    let mut running = 0.0;
    for &x in series {
        running += x - mean;
        cumdev.push(running);
    }

    let range = cumdev.iter().cloned().fold(f64::NEG_INFINITY, f64::max)
        - cumdev.iter().cloned().fold(f64::INFINITY, f64::min);

    // Standard deviation
    let var: f64 = series.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / n as f64;
    let std = var.sqrt();

    if std < 1e-15 {
        return 0.0;
    }

    range / std
}

/// Estimate the Hurst exponent using R/S analysis.
///
/// Divides the series into sub-periods of varying sizes, computes the average
/// R/S for each size, then estimates H from the log-log regression:
///     log(E[R/S]) = H * log(n) + c
///
/// Args:
///     series: Time series of returns or prices.
///     min_window: Minimum sub-period size (default: 20).
///
/// Returns:
///     Hurst exponent estimate.
pub fn hurst_exponent(series: &[f64], min_window: Option<usize>) -> f64 {
    let n = series.len();
    let min_w = min_window.unwrap_or(20);
    assert!(n >= min_w * 2, "Series too short for Hurst estimation");

    // Generate window sizes: powers of 2 and intermediate values
    let max_w = n / 2;
    let mut windows = Vec::new();
    let mut w = min_w;
    while w <= max_w {
        windows.push(w);
        // Add intermediate point for better regression
        let next = (w as f64 * 1.5).ceil() as usize;
        if next < w * 2 && next <= max_w {
            windows.push(next);
        }
        w *= 2;
    }
    windows.sort();
    windows.dedup();

    if windows.len() < 3 {
        // Not enough points for regression — fallback
        return 0.5;
    }

    // Compute average R/S for each window size
    let mut log_ns = Vec::with_capacity(windows.len());
    let mut log_rs = Vec::with_capacity(windows.len());

    for &w in &windows {
        let n_segments = n / w;
        if n_segments == 0 {
            continue;
        }

        let mut rs_sum = 0.0;
        let mut count = 0;
        for seg in 0..n_segments {
            let start = seg * w;
            let end = start + w;
            let rs = rescaled_range(&series[start..end]);
            if rs > 0.0 {
                rs_sum += rs;
                count += 1;
            }
        }

        if count > 0 {
            let avg_rs = rs_sum / count as f64;
            log_ns.push((w as f64).ln());
            log_rs.push(avg_rs.ln());
        }
    }

    if log_ns.len() < 2 {
        return 0.5;
    }

    // OLS: log(R/S) = H * log(n) + c
    let n_pts = log_ns.len() as f64;
    let mean_x: f64 = log_ns.iter().sum::<f64>() / n_pts;
    let mean_y: f64 = log_rs.iter().sum::<f64>() / n_pts;

    let mut sxy = 0.0;
    let mut sxx = 0.0;
    for i in 0..log_ns.len() {
        let dx = log_ns[i] - mean_x;
        sxy += dx * (log_rs[i] - mean_y);
        sxx += dx * dx;
    }

    if sxx < 1e-15 {
        return 0.5;
    }

    let h = sxy / sxx;
    h.clamp(0.0, 1.0)
}

// ---------------------------------------------------------------------------
// PyO3 wrapper
// ---------------------------------------------------------------------------

/// Estimate the Hurst exponent via R/S analysis.
///
/// Args:
///     series: 1D array of time series values.
///     min_window: Minimum sub-period size (default: 20).
///
/// Returns:
///     Hurst exponent (0 < H < 1).
///     H < 0.5 → mean-reverting, H = 0.5 → random walk, H > 0.5 → trending.
#[pyfunction]
#[pyo3(name = "hurst_exponent")]
pub fn hurst_exponent_py(series: Vec<f64>, min_window: Option<usize>) -> PyResult<f64> {
    Ok(hurst_exponent(&series, min_window))
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand::SeedableRng;
    use rand::rngs::StdRng;
    use rand_distr::{Distribution, Normal};

    #[test]
    fn test_hurst_random_walk() {
        // Cumulative sum of iid normals → H ≈ 0.5
        let mut rng = StdRng::seed_from_u64(42);
        let normal = Normal::new(0.0, 1.0).unwrap();
        let n = 10_000;
        let mut series = vec![0.0_f64; n];
        for i in 1..n {
            series[i] = series[i - 1] + normal.sample(&mut rng);
        }
        let h = hurst_exponent(&series, Some(20));
        assert!(h > 0.35 && h < 0.65,
                "Random walk Hurst should be ~0.5, got {}", h);
    }

    #[test]
    fn test_hurst_mean_reverting() {
        // AR(1) with strong mean reversion → H < 0.5
        let mut rng = StdRng::seed_from_u64(77);
        let normal = Normal::new(0.0, 1.0).unwrap();
        let n = 10_000;
        let mut series = vec![0.0_f64; n];
        for i in 1..n {
            series[i] = 0.3 * series[i - 1] + normal.sample(&mut rng);
        }
        let h = hurst_exponent(&series, Some(20));
        assert!(h < 0.55,
                "Mean-reverting series Hurst should be < 0.55, got {}", h);
    }
}
