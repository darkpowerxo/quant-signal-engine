"""
Data generation and loading utilities.

Provides synthetic data generators with known ground-truth parameters,
essential for validating signal detection and backtesting logic.
"""

from __future__ import annotations

import numpy as np
from dataclasses import dataclass


@dataclass
class SyntheticPairParams:
    """Ground-truth parameters for a synthetic cointegrated pair."""

    theta: float  # O-U mean reversion speed
    mu: float  # O-U equilibrium level
    sigma: float  # O-U volatility
    beta: float  # Cointegrating coefficient
    intercept: float  # Cointegrating intercept
    half_life: float  # Expected half-life (ln(2) / theta)


def generate_cointegrated_pair(
    n: int = 5000,
    theta: float = 0.05,
    mu: float = 0.0,
    sigma: float = 0.3,
    beta: float = 1.2,
    intercept: float = 0.0,
    drift: float = 0.0001,
    seed: int | None = None,
) -> tuple[np.ndarray, np.ndarray, SyntheticPairParams]:
    """
    Generate a synthetic cointegrated pair with known parameters.

    The pair follows: Y_t = intercept + beta * X_t + S_t
    where S_t is an Ornstein-Uhlenbeck process (the spread).

    This provides ground-truth data for validating signal detection.

    Args:
        n: Number of observations.
        theta: Mean reversion speed of the spread.
        mu: Equilibrium level of the spread.
        sigma: Volatility of the spread (O-U process).
        beta: Cointegrating coefficient.
        intercept: Cointegrating intercept.
        drift: Drift in the common stochastic trend.
        seed: Random seed for reproducibility.

    Returns:
        (prices_a, prices_b, params): Tuple of price series and true parameters.
    """
    rng = np.random.default_rng(seed)

    # Common stochastic trend (random walk with drift)
    trend_innovations = rng.normal(drift, 0.01, size=n)
    trend = np.cumsum(trend_innovations) + 100.0  # Start at 100

    # O-U spread process (exact discretization, dt=1)
    dt = 1.0
    exp_neg_theta = np.exp(-theta * dt)
    noise_std = np.sqrt(sigma**2 * (1 - np.exp(-2 * theta * dt)) / (2 * theta))

    spread = np.zeros(n)
    spread[0] = mu
    for i in range(1, n):
        spread[i] = (
            spread[i - 1] * exp_neg_theta
            + mu * (1 - exp_neg_theta)
            + noise_std * rng.standard_normal()
        )

    # Construct cointegrated pair
    prices_a = trend + rng.normal(0, 0.005, size=n)  # Small idiosyncratic noise
    prices_b = intercept + beta * prices_a + spread

    params = SyntheticPairParams(
        theta=theta,
        mu=mu,
        sigma=sigma,
        beta=beta,
        intercept=intercept,
        half_life=np.log(2) / theta,
    )

    return prices_a, prices_b, params


def generate_regime_switching_pair(
    n: int = 10000,
    regimes: list[dict] | None = None,
    seed: int | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Generate a pair with regime-switching cointegration.

    Useful for testing robustness of signal detection — real pairs
    frequently switch between cointegrated and non-cointegrated regimes.

    Args:
        n: Number of observations.
        regimes: List of regime dicts with keys: {theta, sigma, duration_mean}.
                 If None, uses default two-regime specification.
        seed: Random seed.

    Returns:
        (prices_a, prices_b, regime_labels): Tuple of prices and regime indicator.
    """
    rng = np.random.default_rng(seed)

    if regimes is None:
        regimes = [
            {"theta": 0.08, "sigma": 0.2, "duration_mean": 500},  # Strong mean reversion
            {"theta": 0.005, "sigma": 0.8, "duration_mean": 200},  # Weak / broken
        ]

    # Generate regime sequence
    regime_labels = np.zeros(n, dtype=int)
    t = 0
    current_regime = 0
    while t < n:
        duration = int(rng.exponential(regimes[current_regime]["duration_mean"]))
        duration = max(duration, 50)  # Minimum regime length
        end = min(t + duration, n)
        regime_labels[t:end] = current_regime
        t = end
        current_regime = (current_regime + 1) % len(regimes)

    # Generate trend
    trend = np.cumsum(rng.normal(0.0001, 0.01, size=n)) + 100.0

    # Generate spread with regime-dependent parameters
    spread = np.zeros(n)
    mu = 0.0
    for i in range(1, n):
        r = regime_labels[i]
        theta = regimes[r]["theta"]
        sigma = regimes[r]["sigma"]
        exp_neg_theta = np.exp(-theta)
        noise_std = np.sqrt(sigma**2 * (1 - np.exp(-2 * theta)) / (2 * theta))
        spread[i] = (
            spread[i - 1] * exp_neg_theta
            + mu * (1 - exp_neg_theta)
            + noise_std * rng.standard_normal()
        )

    prices_a = trend
    prices_b = 1.5 * prices_a + spread

    return prices_a, prices_b, regime_labels


def compute_spread(
    prices_a: np.ndarray,
    prices_b: np.ndarray,
    lookback: int | None = None,
) -> tuple[np.ndarray, float, float]:
    """
    Compute the cointegrating spread between two price series.

    Uses OLS regression: prices_b = intercept + beta * prices_a + spread

    Args:
        prices_a: First price series.
        prices_b: Second price series.
        lookback: If provided, use only the last `lookback` observations
                  for parameter estimation (rolling hedge ratio).

    Returns:
        (spread, beta, intercept): The spread series and estimated parameters.
    """
    if lookback is not None:
        a_fit = prices_a[-lookback:]
        b_fit = prices_b[-lookback:]
    else:
        a_fit = prices_a
        b_fit = prices_b

    # OLS: b = a @ beta + intercept
    A = np.column_stack([a_fit, np.ones(len(a_fit))])
    params, _, _, _ = np.linalg.lstsq(A, b_fit, rcond=None)
    beta, intercept = params[0], params[1]

    spread = prices_b - beta * prices_a - intercept
    return spread, beta, intercept
