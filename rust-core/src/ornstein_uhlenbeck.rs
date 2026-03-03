//! Ornstein-Uhlenbeck process parameter estimation.
//!
//! The O-U process models mean-reverting dynamics:
//!     dS(t) = θ(μ - S(t))dt + σdW(t)
//!
//! For discretized observations at uniform intervals Δt:
//!     S_{t+1} = S_t * e^{-θΔt} + μ(1 - e^{-θΔt}) + ε_t
//!
//! Parameters are estimated via Maximum Likelihood Estimation (MLE).

use pyo3::prelude::*;

/// O-U MLE result.
#[derive(Debug, Clone)]
pub struct OuParams {
    /// Speed of mean reversion.
    pub theta: f64,
    /// Long-run equilibrium level.
    pub mu: f64,
    /// Volatility of the process.
    pub sigma: f64,
    /// Half-life of mean reversion: ln(2) / θ.
    pub half_life: f64,
    /// Log-likelihood of the fitted model.
    pub log_likelihood: f64,
}

/// Estimate Ornstein-Uhlenbeck parameters via MLE.
///
/// Uses the exact discretization:
///     S_{t+1} = a + b * S_t + ε_t
///
/// where:
///     b = exp(-θ * Δt)
///     a = μ * (1 - b)
///     Var(ε) = σ² * (1 - b²) / (2θ)
///
/// Args:
///     series: Observations at uniform time intervals.
///     dt: Time step between observations (default 1.0).
pub fn ou_mle(series: &[f64], dt: f64) -> OuParams {
    let n = series.len();
    assert!(n >= 10, "Need at least 10 observations for O-U MLE");

    let nf = (n - 1) as f64;

    // OLS regression: S_{t+1} = a + b * S_t + ε_t
    let mut sx = 0.0_f64;
    let mut sy = 0.0_f64;
    let mut sxx = 0.0_f64;
    let mut sxy = 0.0_f64;

    for i in 0..(n - 1) {
        let x = series[i];
        let y = series[i + 1];
        sx += x;
        sy += y;
        sxx += x * x;
        sxy += x * y;
    }

    let b = (nf * sxy - sx * sy) / (nf * sxx - sx * sx);
    let a = (sy - b * sx) / nf;

    // Ensure b is in valid range for log
    let b_clamped = b.clamp(1e-10, 1.0 - 1e-10);

    // Map back to continuous parameters
    let theta = -b_clamped.ln() / dt;
    let mu = a / (1.0 - b_clamped);

    // Estimate σ from residual variance
    let var_e = {
        let mut sse = 0.0;
        for i in 0..(n - 1) {
            let predicted = a + b * series[i];
            let residual = series[i + 1] - predicted;
            sse += residual * residual;
        }
        sse / nf
    };

    // σ² = Var(ε) * 2θ / (1 - b²)
    let b2 = b_clamped * b_clamped;
    let sigma_sq = var_e * 2.0 * theta / (1.0 - b2);
    let sigma = sigma_sq.max(0.0).sqrt();

    let half_life = (2.0_f64.ln()) / theta;

    // Log-likelihood
    let log_likelihood = -0.5 * nf * (2.0 * std::f64::consts::PI * var_e).ln()
        - 0.5 * nf; // normalized

    OuParams {
        theta,
        mu,
        sigma,
        half_life,
        log_likelihood,
    }
}

/// Compute the half-life of mean reversion from O-U parameters.
pub fn ou_half_life(series: &[f64], dt: f64) -> f64 {
    ou_mle(series, dt).half_life
}

// ---------------------------------------------------------------------------
// PyO3 wrappers
// ---------------------------------------------------------------------------

/// Estimate Ornstein-Uhlenbeck parameters via Maximum Likelihood.
///
/// Args:
///     series: 1D array of observations at uniform time intervals.
///     dt: Time step between observations (default 1.0).
///
/// Returns:
///     (theta, mu, sigma, half_life, log_likelihood)
#[pyfunction]
#[pyo3(name = "ou_mle")]
pub fn ou_mle_py(series: Vec<f64>, dt: Option<f64>) -> PyResult<(f64, f64, f64, f64, f64)> {
    let params = ou_mle(&series, dt.unwrap_or(1.0));
    Ok((params.theta, params.mu, params.sigma, params.half_life, params.log_likelihood))
}

/// Compute the half-life of mean reversion.
///
/// Args:
///     series: 1D array of observations.
///     dt: Time step (default 1.0).
///
/// Returns:
///     Half-life in units of dt.
#[pyfunction]
#[pyo3(name = "ou_half_life")]
pub fn ou_half_life_py(series: Vec<f64>, dt: Option<f64>) -> PyResult<f64> {
    Ok(ou_half_life(&series, dt.unwrap_or(1.0)))
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand::SeedableRng;
    use rand::rngs::StdRng;
    use rand_distr::{Distribution, Normal};

    /// Generate an O-U process with known parameters for testing.
    fn generate_ou(theta: f64, mu: f64, sigma: f64, dt: f64, n: usize, seed: u64) -> Vec<f64> {
        let mut rng = StdRng::seed_from_u64(seed);
        let normal = Normal::new(0.0, 1.0).unwrap();
        let mut series = vec![mu; n];
        let exp_neg_theta_dt = (-theta * dt).exp();
        let noise_std = (sigma * sigma * (1.0 - (-2.0 * theta * dt).exp()) / (2.0 * theta)).sqrt();

        for i in 1..n {
            series[i] = series[i - 1] * exp_neg_theta_dt
                + mu * (1.0 - exp_neg_theta_dt)
                + noise_std * normal.sample(&mut rng);
        }
        series
    }

    #[test]
    fn test_ou_mle_recovery() {
        let theta_true = 0.1;
        let mu_true = 5.0;
        let sigma_true = 0.5;
        let dt = 1.0;
        let n = 10_000;

        let series = generate_ou(theta_true, mu_true, sigma_true, dt, n, 42);
        let params = ou_mle(&series, dt);

        // Should recover parameters within reasonable tolerance
        assert!((params.theta - theta_true).abs() < 0.02,
                "theta: got {}, expected {}", params.theta, theta_true);
        assert!((params.mu - mu_true).abs() < 0.5,
                "mu: got {}, expected {}", params.mu, mu_true);
        assert!((params.sigma - sigma_true).abs() < 0.1,
                "sigma: got {}, expected {}", params.sigma, sigma_true);
    }

    #[test]
    fn test_ou_half_life() {
        let theta = 0.05;
        let expected_hl = 2.0_f64.ln() / theta; // ~13.86
        let series = generate_ou(theta, 0.0, 0.3, 1.0, 10_000, 77);
        let hl = ou_half_life(&series, 1.0);
        assert!((hl - expected_hl).abs() < 3.0,
                "Half-life: got {}, expected ~{}", hl, expected_hl);
    }
}
