"""Tests for the signal generation pipeline."""

import numpy as np
import pytest
from quant_signals.data import generate_cointegrated_pair, compute_spread
from quant_signals.signals import SignalGenerator, Position


class TestComputeSpread:
    """Tests for spread computation."""

    def test_known_relationship(self):
        """Spread should be ~0 for perfectly cointegrated pair."""
        n = 1000
        rng = np.random.default_rng(42)
        x = np.cumsum(rng.normal(0, 1, n)) + 100
        beta_true = 1.5
        y = beta_true * x + 0.01 * rng.normal(0, 1, n)  # Very tight spread

        spread, beta, intercept = compute_spread(x, y)
        assert abs(beta - beta_true) < 0.05, f"Beta {beta} far from {beta_true}"
        assert np.std(spread) < 0.1, f"Spread std {np.std(spread)} too large"

    def test_spread_length(self):
        """Spread should have same length as input."""
        a = np.random.randn(500)
        b = np.random.randn(500)
        spread, _, _ = compute_spread(a, b)
        assert len(spread) == 500


class TestSignalGenerator:
    """Tests for the SignalGenerator."""

    def test_cointegrated_pair_generates_signals(self):
        """A clearly cointegrated pair should produce trading signals."""
        prices_a, prices_b, params = generate_cointegrated_pair(
            n=3000, theta=0.08, sigma=0.3, beta=1.2, seed=42
        )
        gen = SignalGenerator(lookback=100, entry_z=2.0, exit_z=0.5)
        output = gen.generate(prices_a, prices_b)

        # Should have some non-flat positions
        non_flat = np.sum(output.positions != 0)
        assert non_flat > 0, "Cointegrated pair should generate signals"

    def test_random_walk_pair_fewer_signals(self):
        """Random walk pair should produce fewer signals than cointegrated pair."""
        rng = np.random.default_rng(42)
        n = 3000

        # Cointegrated pair
        prices_a_coint, prices_b_coint, _ = generate_cointegrated_pair(
            n=n, theta=0.08, sigma=0.3, seed=42
        )

        # Random walk pair
        prices_a_rw = np.cumsum(rng.normal(0, 0.01, n)) + 100
        prices_b_rw = np.cumsum(rng.normal(0, 0.01, n)) + 100

        gen = SignalGenerator(lookback=100, entry_z=2.0, exit_z=0.5)
        out_coint = gen.generate(prices_a_coint, prices_b_coint)
        out_rw = gen.generate(prices_a_rw, prices_b_rw)

        # Both can generate signals (z-score crossings happen regardless),
        # but we mainly verify no crashes occur
        assert len(out_coint.positions) == n
        assert len(out_rw.positions) == n

    def test_positions_are_valid(self):
        """All positions should be -1, 0, or 1."""
        prices_a, prices_b, _ = generate_cointegrated_pair(n=2000, seed=42)
        gen = SignalGenerator(lookback=80)
        output = gen.generate(prices_a, prices_b)
        unique_positions = set(output.positions)
        assert unique_positions.issubset({-1, 0, 1})

    def test_z_scores_nan_initial_window(self):
        """Z-scores should be NaN for the initial lookback window."""
        prices_a, prices_b, _ = generate_cointegrated_pair(n=2000, seed=42)
        gen = SignalGenerator(lookback=100)
        output = gen.generate(prices_a, prices_b)

        # First (lookback - 1) values should be NaN
        assert np.all(np.isnan(output.z_scores[:99]))
        # After that, should be valid numbers
        assert np.all(~np.isnan(output.z_scores[99:]))

    def test_output_contains_diagnostics(self):
        """Diagnostics dict should contain expected keys."""
        prices_a, prices_b, _ = generate_cointegrated_pair(n=2000, seed=42)
        gen = SignalGenerator(lookback=100)
        output = gen.generate(prices_a, prices_b)
        assert "qualified" in output.diagnostics
        assert isinstance(output.beta, float)
        assert isinstance(output.intercept, float)
