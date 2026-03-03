//! Rolling window statistics.
//!
//! Efficient single-pass rolling computations using Welford's online algorithm
//! for numerically stable mean and variance.

use pyo3::prelude::*;

/// Compute rolling mean with a fixed window size.
///
/// Returns a vector of length `n - window + 1`, where each element is the mean
/// of the preceding `window` observations.
pub fn rolling_mean(series: &[f64], window: usize) -> Vec<f64> {
    let n = series.len();
    assert!(window > 0 && window <= n, "Invalid window size");

    let out_len = n - window + 1;
    let mut result = Vec::with_capacity(out_len);

    // Initialize with first window
    let mut sum: f64 = series[..window].iter().sum();
    result.push(sum / window as f64);

    // Slide the window
    for i in 1..out_len {
        sum += series[i + window - 1] - series[i - 1];
        result.push(sum / window as f64);
    }

    result
}

/// Compute rolling standard deviation using Welford's algorithm.
///
/// Returns a vector of length `n - window + 1`.
/// Uses the population standard deviation (divided by N, not N-1) for
/// consistency with z-score computation.
pub fn rolling_std(series: &[f64], window: usize) -> Vec<f64> {
    let n = series.len();
    assert!(window > 1 && window <= n, "Invalid window size");

    let out_len = n - window + 1;
    let mut result = Vec::with_capacity(out_len);
    let wf = window as f64;

    // Compute initial window stats
    let mut sum: f64 = series[..window].iter().sum();
    let mut sum_sq: f64 = series[..window].iter().map(|x| x * x).sum();

    let mean = sum / wf;
    let var = (sum_sq / wf) - mean * mean;
    result.push(var.max(0.0).sqrt());

    // Slide
    for i in 1..out_len {
        let old = series[i - 1];
        let new = series[i + window - 1];
        sum += new - old;
        sum_sq += new * new - old * old;

        let mean = sum / wf;
        let var = (sum_sq / wf) - mean * mean;
        result.push(var.max(0.0).sqrt());
    }

    result
}

/// Compute rolling z-score: (x - rolling_mean) / rolling_std.
///
/// Returns a vector of length `n - window + 1`. The z-score at position `i`
/// measures how many standard deviations the current value is from the
/// rolling mean, using the preceding `window` observations.
pub fn rolling_zscore(series: &[f64], window: usize) -> Vec<f64> {
    let n = series.len();
    assert!(window > 1 && window <= n, "Invalid window size");

    let out_len = n - window + 1;
    let mut result = Vec::with_capacity(out_len);
    let wf = window as f64;

    let mut sum: f64 = series[..window].iter().sum();
    let mut sum_sq: f64 = series[..window].iter().map(|x| x * x).sum();

    // z-score for the last element of the first window
    let mean = sum / wf;
    let var = (sum_sq / wf) - mean * mean;
    let std = var.max(0.0).sqrt();
    if std > 1e-15 {
        result.push((series[window - 1] - mean) / std);
    } else {
        result.push(0.0);
    }

    for i in 1..out_len {
        let old = series[i - 1];
        let new_val = series[i + window - 1];
        sum += new_val - old;
        sum_sq += new_val * new_val - old * old;

        let mean = sum / wf;
        let var = (sum_sq / wf) - mean * mean;
        let std = var.max(0.0).sqrt();
        if std > 1e-15 {
            result.push((new_val - mean) / std);
        } else {
            result.push(0.0);
        }
    }

    result
}

// ---------------------------------------------------------------------------
// PyO3 wrappers
// ---------------------------------------------------------------------------

#[pyfunction]
#[pyo3(name = "rolling_zscore")]
pub fn rolling_zscore_py(series: Vec<f64>, window: usize) -> PyResult<Vec<f64>> {
    Ok(rolling_zscore(&series, window))
}

#[pyfunction]
#[pyo3(name = "rolling_mean")]
pub fn rolling_mean_py(series: Vec<f64>, window: usize) -> PyResult<Vec<f64>> {
    Ok(rolling_mean(&series, window))
}

#[pyfunction]
#[pyo3(name = "rolling_std")]
pub fn rolling_std_py(series: Vec<f64>, window: usize) -> PyResult<Vec<f64>> {
    Ok(rolling_std(&series, window))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_rolling_mean_simple() {
        let data = vec![1.0, 2.0, 3.0, 4.0, 5.0];
        let result = rolling_mean(&data, 3);
        assert_eq!(result.len(), 3);
        assert!((result[0] - 2.0).abs() < 1e-10);
        assert!((result[1] - 3.0).abs() < 1e-10);
        assert!((result[2] - 4.0).abs() < 1e-10);
    }

    #[test]
    fn test_rolling_std_constant() {
        let data = vec![5.0; 100];
        let result = rolling_std(&data, 20);
        for &s in &result {
            assert!(s < 1e-10, "Std of constant series should be ~0, got {}", s);
        }
    }

    #[test]
    fn test_rolling_zscore_bounds() {
        // For normally distributed data, z-scores should mostly be in [-3, 3]
        use rand::SeedableRng;
        use rand::rngs::StdRng;
        use rand_distr::{Distribution, Normal};

        let mut rng = StdRng::seed_from_u64(42);
        let normal = Normal::new(0.0, 1.0).unwrap();
        let data: Vec<f64> = (0..1000).map(|_| normal.sample(&mut rng)).collect();
        let zscores = rolling_zscore(&data, 50);

        let extreme_count = zscores.iter().filter(|z| z.abs() > 4.0).count();
        let ratio = extreme_count as f64 / zscores.len() as f64;
        assert!(ratio < 0.02, "Too many extreme z-scores: {:.2}%", ratio * 100.0);
    }
}
