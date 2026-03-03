"""Tests for the walk-forward backtester."""

import numpy as np
import pytest
from quant_signals.data import generate_cointegrated_pair
from quant_signals.signals import SignalGenerator
from quant_signals.backtest import WalkForwardBacktest
from quant_signals.validation import (
    PairTestResult,
    bonferroni_correction,
    benjamini_hochberg_correction,
    validate_signals,
)


class TestWalkForwardBacktest:
    """Tests for the WalkForwardBacktest engine."""

    @pytest.fixture
    def sample_data(self):
        """Generate sample data for testing."""
        prices_a, prices_b, params = generate_cointegrated_pair(
            n=5000, theta=0.05, sigma=0.3, beta=1.2, seed=42
        )
        return prices_a, prices_b, params

    def test_backtest_produces_results(self, sample_data):
        """Backtest should run without errors and produce results."""
        prices_a, prices_b, _ = sample_data
        gen = SignalGenerator(lookback=120, entry_z=2.0, exit_z=0.5)
        bt = WalkForwardBacktest(train_window=500, test_window=100, step_size=50)
        results = bt.run(prices_a, prices_b, gen)

        assert results.total_trades >= 0
        assert isinstance(results.annualized_sharpe, float)
        assert isinstance(results.max_drawdown, float)
        assert len(results.equity_curve) > 0

    def test_equity_curve_is_cumulative(self, sample_data):
        """Equity curve should be cumulative sum of trade PnLs."""
        prices_a, prices_b, _ = sample_data
        gen = SignalGenerator(lookback=100)
        bt = WalkForwardBacktest(train_window=400, test_window=80, step_size=40)
        results = bt.run(prices_a, prices_b, gen)

        if results.total_trades > 0:
            # Last value of equity curve should equal total PnL
            assert abs(results.equity_curve[-1] - results.total_pnl) < 1e-10

    def test_no_future_leakage(self, sample_data):
        """Test windows should never overlap with training windows."""
        prices_a, prices_b, _ = sample_data
        gen = SignalGenerator(lookback=100)
        bt = WalkForwardBacktest(train_window=400, test_window=100, step_size=50)
        results = bt.run(prices_a, prices_b, gen)

        for w in results.windows:
            assert w.test_start >= w.train_end, (
                f"Test start {w.test_start} overlaps with train end {w.train_end}"
            )

    def test_hit_rate_bounds(self, sample_data):
        """Hit rate should be between 0 and 1."""
        prices_a, prices_b, _ = sample_data
        gen = SignalGenerator(lookback=100)
        bt = WalkForwardBacktest(train_window=400, test_window=100, step_size=50)
        results = bt.run(prices_a, prices_b, gen)

        assert 0.0 <= results.hit_rate <= 1.0

    def test_max_drawdown_non_negative(self, sample_data):
        """Max drawdown should be non-negative."""
        prices_a, prices_b, _ = sample_data
        gen = SignalGenerator(lookback=100)
        bt = WalkForwardBacktest(train_window=400, test_window=100)
        results = bt.run(prices_a, prices_b, gen)

        assert results.max_drawdown >= 0

    def test_transaction_costs_reduce_pnl(self, sample_data):
        """Higher transaction costs should reduce total PnL."""
        prices_a, prices_b, _ = sample_data
        gen = SignalGenerator(lookback=100, entry_z=2.0, exit_z=0.5)

        bt_low = WalkForwardBacktest(train_window=500, test_window=100, transaction_cost=0.0)
        bt_high = WalkForwardBacktest(train_window=500, test_window=100, transaction_cost=0.01)

        results_low = bt_low.run(prices_a, prices_b, gen)
        results_high = bt_high.run(prices_a, prices_b, gen)

        if results_low.total_trades > 0 and results_high.total_trades > 0:
            assert results_high.total_pnl <= results_low.total_pnl + 1e-10


class TestValidation:
    """Tests for multiple hypothesis correction."""

    def _make_results(self, pvalues):
        """Helper to create PairTestResult list from p-values."""
        return [
            PairTestResult(pair_id=f"P{i}", raw_pvalue=p, half_life=20.0)
            for i, p in enumerate(pvalues)
        ]

    def test_bonferroni_corrects_upward(self):
        """Bonferroni should increase p-values."""
        results = self._make_results([0.01, 0.03, 0.05, 0.10])
        corrected = bonferroni_correction(results, alpha=0.05)
        for orig, corr in zip(results, corrected):
            assert corr.adjusted_pvalue >= orig.raw_pvalue

    def test_bonferroni_single_test(self):
        """With one test, Bonferroni should not change the p-value."""
        results = self._make_results([0.03])
        corrected = bonferroni_correction(results, alpha=0.05)
        assert abs(corrected[0].adjusted_pvalue - 0.03) < 1e-10

    def test_bh_less_conservative(self):
        """BH should reject at least as many as Bonferroni (often more)."""
        # Mix of low and high p-values
        pvals = [0.001, 0.005, 0.01, 0.05, 0.10, 0.20, 0.50, 0.80]
        results = self._make_results(pvals)

        bonf = bonferroni_correction(results, alpha=0.05)
        bh = benjamini_hochberg_correction(results, alpha=0.05)

        n_bonf = sum(1 for r in bonf if r.rejected)
        n_bh = sum(1 for r in bh if r.rejected)
        assert n_bh >= n_bonf

    def test_bh_monotonicity(self):
        """BH adjusted p-values should be monotone with raw p-values."""
        pvals = sorted([0.001, 0.01, 0.03, 0.05, 0.1, 0.5])
        results = self._make_results(pvals)
        corrected = benjamini_hochberg_correction(results, alpha=0.05)

        adj_pvals = [r.adjusted_pvalue for r in corrected]
        for i in range(1, len(adj_pvals)):
            assert adj_pvals[i] >= adj_pvals[i - 1] - 1e-10

    def test_validate_signals_output(self):
        """validate_signals should return properly structured output."""
        results = self._make_results([0.01, 0.05, 0.10, 0.50])
        validation = validate_signals(results, method="benjamini-hochberg", alpha=0.05)

        assert validation.n_pairs_tested == 4
        assert validation.n_pairs_rejected >= 0
        assert len(validation.results) == 4
        assert isinstance(validation.summary(), str)

    def test_all_significant(self):
        """All very low p-values should remain significant after correction."""
        results = self._make_results([0.0001, 0.0002, 0.0003])
        validation = validate_signals(results, method="bonferroni", alpha=0.05)
        assert validation.n_pairs_rejected == 3
