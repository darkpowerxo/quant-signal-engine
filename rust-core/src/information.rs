//! Information-theoretic measures for dependency detection.
//!
//! Implements the Kraskov-Stögbauer-Grassberger (KSG) estimator for
//! mutual information, which can detect non-linear dependencies between
//! time series — a significant advantage over linear correlation.

use pyo3::prelude::*;

/// Digamma function (Ψ) via asymptotic expansion.
///
/// For x >= 6, uses the asymptotic series. For x < 6, uses the
/// recurrence relation Ψ(x) = Ψ(x+1) - 1/x.
fn digamma(mut x: f64) -> f64 {
    let mut result = 0.0;
    // Shift up to x >= 6 for asymptotic accuracy
    while x < 6.0 {
        result -= 1.0 / x;
        x += 1.0;
    }
    // Asymptotic expansion
    result += x.ln() - 0.5 / x;
    let x2 = x * x;
    result -= 1.0 / (12.0 * x2);
    result += 1.0 / (120.0 * x2 * x2);
    result -= 1.0 / (252.0 * x2 * x2 * x2);
    result
}

/// KSG mutual information estimator (Algorithm 1).
///
/// Estimates I(X; Y) without assuming any particular distribution,
/// using k-nearest neighbor distances in the joint and marginal spaces.
///
/// Args:
///     x: First variable (1D).
///     y: Second variable (1D, same length as x).
///     k: Number of nearest neighbors (default: 3).
///
/// Returns:
///     Estimated mutual information in nats.
pub fn mutual_information_ksg(x: &[f64], y: &[f64], k: usize) -> f64 {
    let n = x.len();
    assert_eq!(n, y.len(), "x and y must have equal length");
    assert!(n > k + 1, "Need more samples than k");

    // For each point i, find the k-th nearest neighbor distance in the joint
    // space using the Chebyshev (max) norm, then count the number of points
    // within that distance in each marginal.

    let mut n_x = vec![0_usize; n];
    let mut n_y = vec![0_usize; n];

    for i in 0..n {
        // Compute joint distances to all other points
        let mut dists: Vec<(usize, f64)> = (0..n)
            .filter(|&j| j != i)
            .map(|j| {
                let dx = (x[i] - x[j]).abs();
                let dy = (y[i] - y[j]).abs();
                (j, dx.max(dy)) // Chebyshev norm
            })
            .collect();

        // Find k-th nearest neighbor
        dists.sort_by(|a, b| a.1.partial_cmp(&b.1).unwrap());
        let epsilon = dists[k - 1].1;

        // Count points strictly within epsilon in each marginal
        for j in 0..n {
            if j == i {
                continue;
            }
            if (x[i] - x[j]).abs() < epsilon {
                n_x[i] += 1;
            }
            if (y[i] - y[j]).abs() < epsilon {
                n_y[i] += 1;
            }
        }
    }

    // MI = ψ(k) - <ψ(n_x + 1) + ψ(n_y + 1)> + ψ(n)
    let psi_k = digamma(k as f64);
    let psi_n = digamma(n as f64);

    let avg_psi: f64 = (0..n)
        .map(|i| digamma(n_x[i] as f64 + 1.0) + digamma(n_y[i] as f64 + 1.0))
        .sum::<f64>()
        / n as f64;

    let mi = psi_k - avg_psi + psi_n;
    mi.max(0.0) // MI is non-negative
}

// ---------------------------------------------------------------------------
// PyO3 wrapper
// ---------------------------------------------------------------------------

/// Estimate mutual information using the KSG estimator.
///
/// Detects non-linear dependencies between two variables.
///
/// Args:
///     x: 1D array.
///     y: 1D array (same length as x).
///     k: Number of nearest neighbors (default: 3).
///
/// Returns:
///     Estimated mutual information in nats (>= 0).
///     Higher values indicate stronger dependency.
#[pyfunction]
#[pyo3(name = "mutual_information")]
pub fn mutual_information_py(x: Vec<f64>, y: Vec<f64>, k: Option<usize>) -> PyResult<f64> {
    Ok(mutual_information_ksg(&x, &y, k.unwrap_or(3)))
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand::SeedableRng;
    use rand::rngs::StdRng;
    use rand_distr::{Distribution, Normal};

    #[test]
    fn test_digamma_known_values() {
        // ψ(1) = -γ ≈ -0.5772
        assert!((digamma(1.0) - (-0.5772)).abs() < 0.001);
        // ψ(2) = 1 - γ ≈ 0.4228
        assert!((digamma(2.0) - 0.4228).abs() < 0.001);
    }

    #[test]
    fn test_mi_independent() {
        // Independent variables should have MI ≈ 0
        let mut rng = StdRng::seed_from_u64(42);
        let normal = Normal::new(0.0, 1.0).unwrap();
        let n = 500;
        let x: Vec<f64> = (0..n).map(|_| normal.sample(&mut rng)).collect();
        let y: Vec<f64> = (0..n).map(|_| normal.sample(&mut rng)).collect();
        let mi = mutual_information_ksg(&x, &y, 3);
        assert!(mi < 0.15, "Independent MI should be ~0, got {}", mi);
    }

    #[test]
    fn test_mi_dependent() {
        // Y = X + small noise → high MI
        let mut rng = StdRng::seed_from_u64(99);
        let normal = Normal::new(0.0, 0.1).unwrap();
        let n = 500;
        let x: Vec<f64> = (0..n).map(|i| (i as f64 * 0.1).sin()).collect();
        let y: Vec<f64> = x.iter().map(|&xi| xi + normal.sample(&mut rng)).collect();
        let mi = mutual_information_ksg(&x, &y, 3);
        assert!(mi > 0.5, "Dependent MI should be high, got {}", mi);
    }

    #[test]
    fn test_mi_nonlinear() {
        // Y = X² + noise → MI should detect nonlinear dependency
        let mut rng = StdRng::seed_from_u64(77);
        let normal_x = Normal::new(0.0, 1.0).unwrap();
        let normal_e = Normal::new(0.0, 0.3).unwrap();
        let n = 500;
        let x: Vec<f64> = (0..n).map(|_| normal_x.sample(&mut rng)).collect();
        let y: Vec<f64> = x.iter().map(|&xi| xi * xi + normal_e.sample(&mut rng)).collect();
        let mi = mutual_information_ksg(&x, &y, 3);
        // Correlation would miss this, but MI should detect it
        assert!(mi > 0.2, "Nonlinear dependency MI should be > 0.2, got {}", mi);
    }
}
