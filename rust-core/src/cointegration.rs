//! Cointegration and stationarity tests.
//!
//! Implements the Augmented Dickey-Fuller (ADF) test for unit roots and the
//! Engle-Granger two-step cointegration test for identifying mean-reverting pairs.

use pyo3::prelude::*;

// ---------------------------------------------------------------------------
// ADF critical values (MacKinnon 1994, "constant" case, interpolated)
// ---------------------------------------------------------------------------

/// Returns the ADF critical value for a given significance level and sample size.
/// Uses MacKinnon (1994) response surface coefficients for the "constant" case.
fn adf_critical_value(significance: f64, n: usize) -> f64 {
    // Coefficients: (tau_inf, tau_1, tau_2) for 1%, 5%, 10%
    let (tau_inf, tau_1, tau_2) = if significance <= 0.01 {
        (-3.4336, -5.999, -29.25)
    } else if significance <= 0.05 {
        (-2.8621, -2.738, -8.36)
    } else {
        (-2.5671, -1.438, -4.48)
    };
    let nf = n as f64;
    tau_inf + tau_1 / nf + tau_2 / (nf * nf)
}

/// Approximate p-value from ADF test statistic using MacKinnon (1994) surface.
fn adf_p_value(stat: f64, n: usize) -> f64 {
    // Simple linear interpolation between known critical values
    let cv01 = adf_critical_value(0.01, n);
    let cv05 = adf_critical_value(0.05, n);
    let cv10 = adf_critical_value(0.10, n);

    if stat <= cv01 {
        // Extrapolate below 1%
        let slope = (0.05 - 0.01) / (cv05 - cv01);
        (0.01 + slope * (stat - cv01)).max(0.0001)
    } else if stat <= cv05 {
        let t = (stat - cv01) / (cv05 - cv01);
        0.01 + t * (0.05 - 0.01)
    } else if stat <= cv10 {
        let t = (stat - cv05) / (cv10 - cv05);
        0.05 + t * (0.10 - 0.05)
    } else {
        // Above 10% critical value — not significant
        let slope = (0.50 - 0.10) / (cv10 + 2.0 - cv10); // rough extrapolation
        (0.10 + slope * (stat - cv10)).min(1.0)
    }
}

/// Result of an Augmented Dickey-Fuller test.
#[derive(Debug, Clone)]
pub struct AdfResult {
    pub test_statistic: f64,
    pub p_value: f64,
    pub critical_values: [(f64, f64); 3], // [(significance, cv), ...]
    pub n_obs: usize,
    pub n_lags: usize,
}

/// Augmented Dickey-Fuller test for a unit root.
///
/// Tests H0: series has a unit root (non-stationary)
/// vs  H1: series is stationary.
///
/// Uses OLS regression: ΔY_t = α + γ*Y_{t-1} + Σ β_i*ΔY_{t-i} + ε_t
/// The test statistic is t-ratio for γ.
pub fn adf_test(series: &[f64], max_lags: Option<usize>) -> AdfResult {
    let n = series.len();
    assert!(n >= 20, "Series too short for ADF test (need >= 20 observations)");

    // Determine lag order using Schwert (1989) rule: floor(12 * (n/100)^0.25)
    let n_lags = max_lags.unwrap_or_else(|| {
        let schwert = (12.0 * (n as f64 / 100.0).powf(0.25)).floor() as usize;
        schwert.min(n / 4) // cap at n/4
    });

    // Compute first differences
    let dy: Vec<f64> = series.windows(2).map(|w| w[1] - w[0]).collect();
    let dy_len = dy.len();

    // Build regression matrices
    // Y = [ΔY_{p+1}, ..., ΔY_{n-1}]
    // X = [1, Y_{t-1}, ΔY_{t-1}, ΔY_{t-2}, ..., ΔY_{t-p}]
    let start = n_lags;
    let nobs = dy_len - start;
    assert!(nobs > n_lags + 2, "Not enough observations after lagging");

    // Number of regressors: constant + Y_{t-1} + p lagged differences
    let k = 2 + n_lags;
    let mut x_mat = vec![0.0_f64; nobs * k];
    let mut y_vec = vec![0.0_f64; nobs];

    for i in 0..nobs {
        let t = start + i;
        y_vec[i] = dy[t];
        x_mat[i * k] = 1.0; // constant
        x_mat[i * k + 1] = series[t]; // Y_{t-1} (level)
        for lag in 0..n_lags {
            x_mat[i * k + 2 + lag] = dy[t - 1 - lag]; // lagged ΔY
        }
    }

    // OLS: β = (X'X)^{-1} X'Y — use normal equations with Cholesky-like approach
    let beta = ols_solve(&x_mat, &y_vec, nobs, k);

    // Compute residuals and standard error of γ (beta[1])
    let mut rss = 0.0;
    for i in 0..nobs {
        let mut y_hat = 0.0;
        for j in 0..k {
            y_hat += x_mat[i * k + j] * beta[j];
        }
        let resid = y_vec[i] - y_hat;
        rss += resid * resid;
    }
    let sigma2 = rss / (nobs - k) as f64;

    // Compute (X'X)^{-1} diagonal element for γ
    let xtx_inv = xtx_inverse(&x_mat, nobs, k);
    let se_gamma = (sigma2 * xtx_inv[1 * k + 1]).sqrt();

    let test_stat = beta[1] / se_gamma;
    let p_val = adf_p_value(test_stat, nobs);

    AdfResult {
        test_statistic: test_stat,
        p_value: p_val,
        critical_values: [
            (0.01, adf_critical_value(0.01, nobs)),
            (0.05, adf_critical_value(0.05, nobs)),
            (0.10, adf_critical_value(0.10, nobs)),
        ],
        n_obs: nobs,
        n_lags,
    }
}

/// Engle-Granger two-step cointegration test.
///
/// Step 1: Regress Y on X to get the cointegrating residual.
/// Step 2: Run ADF test on the residual.
///
/// Returns (adf_result, beta, intercept) where the cointegrating relationship is:
/// residual = Y - intercept - beta * X
pub fn engle_granger(y: &[f64], x: &[f64], max_lags: Option<usize>) -> (AdfResult, f64, f64) {
    assert_eq!(y.len(), x.len(), "Series must have equal length");
    let n = y.len();

    // Step 1: OLS regression Y = α + β*X + ε
    let x_mean: f64 = x.iter().sum::<f64>() / n as f64;
    let y_mean: f64 = y.iter().sum::<f64>() / n as f64;

    let mut sxy = 0.0;
    let mut sxx = 0.0;
    for i in 0..n {
        let dx = x[i] - x_mean;
        sxy += dx * (y[i] - y_mean);
        sxx += dx * dx;
    }
    let beta = sxy / sxx;
    let intercept = y_mean - beta * x_mean;

    // Compute residuals
    let residuals: Vec<f64> = (0..n).map(|i| y[i] - intercept - beta * x[i]).collect();

    // Step 2: ADF test on residuals
    // Note: Critical values for Engle-Granger are more negative than standard ADF
    // because the residuals are estimated, not observed. We use the standard ADF
    // as an approximation and note this in documentation.
    let adf = adf_test(&residuals, max_lags);

    (adf, beta, intercept)
}

// ---------------------------------------------------------------------------
// Linear algebra helpers (no external dependency for transparency)
// ---------------------------------------------------------------------------

/// Solve OLS via normal equations: β = (X'X)^{-1} X'y
fn ols_solve(x: &[f64], y: &[f64], n: usize, k: usize) -> Vec<f64> {
    // Compute X'X (k x k)
    let mut xtx = vec![0.0_f64; k * k];
    for i in 0..n {
        for r in 0..k {
            for c in 0..k {
                xtx[r * k + c] += x[i * k + r] * x[i * k + c];
            }
        }
    }
    // Compute X'y (k x 1)
    let mut xty = vec![0.0_f64; k];
    for i in 0..n {
        for r in 0..k {
            xty[r] += x[i * k + r] * y[i];
        }
    }
    // Solve via Gaussian elimination with partial pivoting
    gauss_solve(&mut xtx, &mut xty, k)
}

/// (X'X)^{-1} via Gauss-Jordan elimination.
fn xtx_inverse(x: &[f64], n: usize, k: usize) -> Vec<f64> {
    let mut xtx = vec![0.0_f64; k * k];
    for i in 0..n {
        for r in 0..k {
            for c in 0..k {
                xtx[r * k + c] += x[i * k + r] * x[i * k + c];
            }
        }
    }
    // Augment with identity
    let mut aug = vec![0.0_f64; k * 2 * k];
    for r in 0..k {
        for c in 0..k {
            aug[r * 2 * k + c] = xtx[r * k + c];
        }
        aug[r * 2 * k + k + r] = 1.0;
    }
    // Gauss-Jordan
    for col in 0..k {
        // Partial pivoting
        let mut max_row = col;
        let mut max_val = aug[col * 2 * k + col].abs();
        for row in (col + 1)..k {
            let val = aug[row * 2 * k + col].abs();
            if val > max_val {
                max_val = val;
                max_row = row;
            }
        }
        if max_row != col {
            for c in 0..(2 * k) {
                aug.swap(col * 2 * k + c, max_row * 2 * k + c);
            }
        }
        let pivot = aug[col * 2 * k + col];
        assert!(pivot.abs() > 1e-12, "Singular matrix in XtX inverse");
        for c in 0..(2 * k) {
            aug[col * 2 * k + c] /= pivot;
        }
        for row in 0..k {
            if row == col {
                continue;
            }
            let factor = aug[row * 2 * k + col];
            for c in 0..(2 * k) {
                aug[row * 2 * k + c] -= factor * aug[col * 2 * k + c];
            }
        }
    }
    // Extract inverse
    let mut inv = vec![0.0_f64; k * k];
    for r in 0..k {
        for c in 0..k {
            inv[r * k + c] = aug[r * 2 * k + k + c];
        }
    }
    inv
}

/// Gaussian elimination with partial pivoting.
fn gauss_solve(a: &mut [f64], b: &mut [f64], n: usize) -> Vec<f64> {
    for col in 0..n {
        // Partial pivoting
        let mut max_row = col;
        let mut max_val = a[col * n + col].abs();
        for row in (col + 1)..n {
            let val = a[row * n + col].abs();
            if val > max_val {
                max_val = val;
                max_row = row;
            }
        }
        if max_row != col {
            for c in 0..n {
                a.swap(col * n + c, max_row * n + c);
            }
            b.swap(col, max_row);
        }
        let pivot = a[col * n + col];
        assert!(pivot.abs() > 1e-12, "Singular matrix in Gauss solve");
        // Eliminate below
        for row in (col + 1)..n {
            let factor = a[row * n + col] / pivot;
            for c in col..n {
                a[row * n + c] -= factor * a[col * n + c];
            }
            b[row] -= factor * b[col];
        }
    }
    // Back substitution
    let mut x = vec![0.0_f64; n];
    for row in (0..n).rev() {
        let mut sum = b[row];
        for col in (row + 1)..n {
            sum -= a[row * n + col] * x[col];
        }
        x[row] = sum / a[row * n + row];
    }
    x
}

// ---------------------------------------------------------------------------
// PyO3 wrappers
// ---------------------------------------------------------------------------

/// Augmented Dickey-Fuller test for stationarity.
///
/// Args:
///     series: 1D array of time series values.
///     max_lags: Optional maximum lag order. If None, uses Schwert (1989) rule.
///
/// Returns:
///     (test_statistic, p_value, {1%: cv, 5%: cv, 10%: cv}, n_obs, n_lags)
#[pyfunction]
#[pyo3(name = "adf_test")]
pub fn adf_test_py(series: Vec<f64>, max_lags: Option<usize>) -> PyResult<(f64, f64, Vec<(f64, f64)>, usize, usize)> {
    let result = adf_test(&series, max_lags);
    Ok((
        result.test_statistic,
        result.p_value,
        result.critical_values.to_vec(),
        result.n_obs,
        result.n_lags,
    ))
}

/// Engle-Granger cointegration test.
///
/// Args:
///     y: 1D array (dependent variable).
///     x: 1D array (independent variable).
///     max_lags: Optional maximum lag order for ADF step.
///
/// Returns:
///     (test_statistic, p_value, beta, intercept, critical_values)
#[pyfunction]
#[pyo3(name = "engle_granger")]
pub fn engle_granger_py(y: Vec<f64>, x: Vec<f64>, max_lags: Option<usize>) -> PyResult<(f64, f64, f64, f64, Vec<(f64, f64)>)> {
    let (adf, beta, intercept) = engle_granger(&y, &x, max_lags);
    Ok((
        adf.test_statistic,
        adf.p_value,
        beta,
        intercept,
        adf.critical_values.to_vec(),
    ))
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use rand::Rng;
    use rand::SeedableRng;
    use rand::rngs::StdRng;
    use rand_distr::{Distribution, Normal};

    #[test]
    fn test_adf_stationary_series() {
        // AR(1) with coefficient < 1 should be stationary
        let mut rng = StdRng::seed_from_u64(42);
        let normal = Normal::new(0.0, 1.0).unwrap();
        let n = 2000;
        let mut series = vec![0.0_f64; n];
        for i in 1..n {
            series[i] = 0.5 * series[i - 1] + normal.sample(&mut rng);
        }
        let result = adf_test(&series, Some(4));
        // Should reject null of unit root (test stat should be very negative)
        assert!(result.test_statistic < result.critical_values[2].1,
                "Stationary AR(1) should reject unit root at 10%: stat={}, cv={}",
                result.test_statistic, result.critical_values[2].1);
    }

    #[test]
    fn test_adf_random_walk() {
        // Random walk should NOT be stationary
        let mut rng = StdRng::seed_from_u64(123);
        let normal = Normal::new(0.0, 1.0).unwrap();
        let n = 2000;
        let mut series = vec![0.0_f64; n];
        for i in 1..n {
            series[i] = series[i - 1] + normal.sample(&mut rng);
        }
        let result = adf_test(&series, Some(4));
        // Should NOT reject null — test stat should be > 5% critical value
        assert!(result.test_statistic > result.critical_values[1].1,
                "Random walk should NOT reject unit root at 5%: stat={}, cv={}",
                result.test_statistic, result.critical_values[1].1);
    }

    #[test]
    fn test_engle_granger_cointegrated() {
        let mut rng = StdRng::seed_from_u64(99);
        let normal = Normal::new(0.0, 1.0).unwrap();
        let n = 2000;
        let beta_true = 1.5;

        // Common stochastic trend
        let mut trend = vec![0.0_f64; n];
        for i in 1..n {
            trend[i] = trend[i - 1] + normal.sample(&mut rng);
        }

        // Cointegrated pair: Y = beta * X + stationary noise
        let x: Vec<f64> = (0..n).map(|i| trend[i] + 0.3 * normal.sample(&mut rng)).collect();
        let y: Vec<f64> = (0..n).map(|i| beta_true * x[i] + 0.5 * normal.sample(&mut rng)).collect();

        let (adf, beta_hat, _intercept) = engle_granger(&y, &x, Some(4));

        // Beta should be close to true value
        assert!((beta_hat - beta_true).abs() < 0.1,
                "Beta estimate {} far from true {}", beta_hat, beta_true);

        // Should reject null of no cointegration
        assert!(adf.test_statistic < adf.critical_values[1].1,
                "Cointegrated pair should reject no-cointegration: stat={}, cv={}",
                adf.test_statistic, adf.critical_values[1].1);
    }
}
