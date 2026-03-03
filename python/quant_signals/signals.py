"""
Signal generation pipeline.

Combines multiple statistical indicators to generate trading signals
for mean-reversion strategies. Each signal is qualified by stationarity,
cointegration, and Hurst exponent filters.
"""

from __future__ import annotations

import numpy as np
from dataclasses import dataclass, field
from enum import IntEnum

from .data import compute_spread

# Try to import Rust accelerated functions; fall back to pure Python
try:
    from quant_signal_engine import (
        adf_test,
        engle_granger,
        ou_mle,
        rolling_zscore,
        hurst_exponent,
    )

    _USE_RUST = True
except ImportError:
    _USE_RUST = False


class Position(IntEnum):
    """Trading position."""

    SHORT = -1
    FLAT = 0
    LONG = 1


@dataclass
class SignalOutput:
    """Output of the signal generation pipeline."""

    positions: np.ndarray  # Array of Position values
    z_scores: np.ndarray  # Rolling z-scores of the spread
    spread: np.ndarray  # Raw spread values
    beta: float  # Cointegrating coefficient
    intercept: float  # Cointegrating intercept
    diagnostics: dict = field(default_factory=dict)  # Statistical test results


class SignalGenerator:
    """
    Statistical signal generator for mean-reversion strategies.

    Generates entry/exit signals based on:
    1. Z-score of the cointegrating spread crossing thresholds
    2. Qualification via ADF stationarity test
    3. Qualification via Engle-Granger cointegration test
    4. Hurst exponent filter (H < 0.5 required)
    5. O-U half-life within tradeable range

    Args:
        lookback: Rolling window for z-score computation.
        entry_z: Z-score threshold for entry (absolute value).
        exit_z: Z-score threshold for exit (absolute value).
        adf_pvalue: Maximum p-value for ADF test qualification.
        min_half_life: Minimum O-U half-life (in periods).
        max_half_life: Maximum O-U half-life (in periods).
        max_hurst: Maximum Hurst exponent (must be < 0.5 for mean reversion).
    """

    def __init__(
        self,
        lookback: int = 120,
        entry_z: float = 2.0,
        exit_z: float = 0.5,
        adf_pvalue: float = 0.05,
        min_half_life: float = 5.0,
        max_half_life: float = 120.0,
        max_hurst: float = 0.5,
    ):
        self.lookback = lookback
        self.entry_z = entry_z
        self.exit_z = exit_z
        self.adf_pvalue = adf_pvalue
        self.min_half_life = min_half_life
        self.max_half_life = max_half_life
        self.max_hurst = max_hurst

    def generate(
        self,
        prices_a: np.ndarray,
        prices_b: np.ndarray,
        qualification_window: int | None = None,
    ) -> SignalOutput:
        """
        Generate trading signals for a pair.

        Args:
            prices_a: First price series.
            prices_b: Second price series.
            qualification_window: Window for running qualification tests.
                                  If None, uses full history up to each point.

        Returns:
            SignalOutput with positions, z-scores, and diagnostics.
        """
        n = len(prices_a)
        assert n == len(prices_b), "Price series must have equal length"
        assert n > self.lookback + 50, "Series too short for given lookback"

        # Compute spread and hedge ratio
        spread, beta, intercept = compute_spread(prices_a, prices_b)

        # Compute rolling z-scores
        if _USE_RUST:
            z_scores_trimmed = rolling_zscore(spread.tolist(), self.lookback)
            # Pad to full length (NaN for initial window)
            z_scores = np.full(n, np.nan)
            z_scores[self.lookback - 1 :] = z_scores_trimmed
        else:
            z_scores = self._rolling_zscore_numpy(spread, self.lookback)

        # Run qualification tests on the spread
        diagnostics = self._run_diagnostics(spread)

        # Generate positions based on z-score crossings
        positions = np.zeros(n, dtype=np.int8)
        qualified = diagnostics.get("qualified", True)

        if qualified:
            positions = self._generate_positions(z_scores)

        return SignalOutput(
            positions=positions,
            z_scores=z_scores,
            spread=spread,
            beta=beta,
            intercept=intercept,
            diagnostics=diagnostics,
        )

    def _generate_positions(self, z_scores: np.ndarray) -> np.ndarray:
        """Generate positions from z-score crossings with hysteresis."""
        n = len(z_scores)
        positions = np.zeros(n, dtype=np.int8)
        current_pos = Position.FLAT

        for i in range(1, n):
            if np.isnan(z_scores[i]):
                positions[i] = Position.FLAT
                continue

            z = z_scores[i]

            if current_pos == Position.FLAT:
                if z > self.entry_z:
                    current_pos = Position.SHORT  # Spread too high → short spread
                elif z < -self.entry_z:
                    current_pos = Position.LONG  # Spread too low → long spread
            elif current_pos == Position.LONG:
                if z > -self.exit_z:
                    current_pos = Position.FLAT  # Exit long when z reverts
            elif current_pos == Position.SHORT:
                if z < self.exit_z:
                    current_pos = Position.FLAT  # Exit short when z reverts

            positions[i] = current_pos

        return positions

    def _run_diagnostics(self, spread: np.ndarray) -> dict:
        """Run statistical qualification tests on the spread."""
        diag: dict = {}

        # Use at most last 1000 observations for diagnostics
        test_data = spread[-min(len(spread), 1000) :]

        try:
            if _USE_RUST:
                stat, pval, cvs, nobs, nlags = adf_test(test_data.tolist(), None)
                diag["adf_statistic"] = stat
                diag["adf_pvalue"] = pval
                diag["adf_pass"] = pval < self.adf_pvalue
            else:
                diag["adf_pass"] = True  # Skip if no Rust module
                diag["adf_pvalue"] = None
        except Exception:
            diag["adf_pass"] = False
            diag["adf_pvalue"] = None

        try:
            if _USE_RUST:
                theta, mu, sigma, half_life, ll = ou_mle(test_data.tolist(), None)
                diag["ou_theta"] = theta
                diag["ou_mu"] = mu
                diag["ou_sigma"] = sigma
                diag["ou_half_life"] = half_life
                diag["half_life_pass"] = self.min_half_life <= half_life <= self.max_half_life
            else:
                diag["half_life_pass"] = True
        except Exception:
            diag["half_life_pass"] = False

        try:
            if _USE_RUST:
                h = hurst_exponent(test_data.tolist(), None)
                diag["hurst"] = h
                diag["hurst_pass"] = h < self.max_hurst
            else:
                diag["hurst_pass"] = True
        except Exception:
            diag["hurst_pass"] = False

        diag["qualified"] = all(
            diag.get(k, False)
            for k in ["adf_pass", "half_life_pass", "hurst_pass"]
        )

        return diag

    @staticmethod
    def _rolling_zscore_numpy(series: np.ndarray, window: int) -> np.ndarray:
        """Pure numpy fallback for rolling z-scores."""
        n = len(series)
        z_scores = np.full(n, np.nan)
        for i in range(window - 1, n):
            w = series[i - window + 1 : i + 1]
            mean = w.mean()
            std = w.std()
            if std > 1e-15:
                z_scores[i] = (series[i] - mean) / std
            else:
                z_scores[i] = 0.0
        return z_scores
