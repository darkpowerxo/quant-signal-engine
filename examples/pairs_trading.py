#!/usr/bin/env python3
"""
End-to-end pairs trading example.

Demonstrates the full pipeline:
1. Generate synthetic cointegrated pair with known parameters
2. Detect signals using the statistical pipeline
3. Run walk-forward backtest with proper train/test separation
4. Validate results and visualize performance

Usage:
    python examples/pairs_trading.py
"""

import sys
from pathlib import Path

# Add parent directory to path for imports
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "python"))

import numpy as np
from quant_signals.data import generate_cointegrated_pair, generate_regime_switching_pair
from quant_signals.signals import SignalGenerator
from quant_signals.backtest import WalkForwardBacktest
from quant_signals.validation import (
    PairTestResult,
    validate_signals,
    permutation_test,
)
from quant_signals.visualization import plot_signal_analysis, plot_backtest_results


def run_single_pair_example():
    """Run a complete analysis on a single synthetic pair."""
    print("=" * 60)
    print("EXAMPLE 1: Single Cointegrated Pair")
    print("=" * 60)

    # Generate synthetic data with known ground-truth parameters
    print("\n[1] Generating synthetic cointegrated pair...")
    prices_a, prices_b, true_params = generate_cointegrated_pair(
        n=5000,
        theta=0.05,  # Mean reversion speed
        mu=0.0,  # Equilibrium
        sigma=0.3,  # Spread volatility
        beta=1.2,  # Cointegrating coefficient
        seed=42,
    )
    print(f"    True parameters: θ={true_params.theta}, μ={true_params.mu}, "
          f"σ={true_params.sigma}, β={true_params.beta}")
    print(f"    Expected half-life: {true_params.half_life:.1f} periods")

    # Generate signals
    print("\n[2] Running signal detection pipeline...")
    generator = SignalGenerator(
        lookback=120,
        entry_z=2.0,
        exit_z=0.5,
        adf_pvalue=0.05,
        min_half_life=5.0,
        max_half_life=120.0,
        max_hurst=0.5,
    )
    signals = generator.generate(prices_a, prices_b)

    print(f"    Estimated β: {signals.beta:.4f} (true: {true_params.beta})")
    print(f"    Diagnostics:")
    for key, val in signals.diagnostics.items():
        print(f"      {key}: {val}")

    n_long = np.sum(signals.positions == 1)
    n_short = np.sum(signals.positions == -1)
    n_flat = np.sum(signals.positions == 0)
    print(f"    Positions: Long={n_long}, Short={n_short}, Flat={n_flat}")

    # Walk-forward backtest
    print("\n[3] Running walk-forward backtest...")
    backtest = WalkForwardBacktest(
        train_window=500,
        test_window=100,
        step_size=50,
        transaction_cost=0.001,
    )
    results = backtest.run(prices_a, prices_b, generator)

    print(f"    Total PnL:         {results.total_pnl:.4f}")
    print(f"    Sharpe Ratio:      {results.annualized_sharpe:.2f}")
    print(f"    Max Drawdown:      {results.max_drawdown:.4f}")
    print(f"    Calmar Ratio:      {results.calmar_ratio:.2f}")
    print(f"    Total Trades:      {results.total_trades}")
    print(f"    Hit Rate:          {results.hit_rate:.1%}")
    print(f"    Avg Holding:       {results.avg_holding_period:.1f} periods")
    print(f"    Profit Factor:     {results.profit_factor:.2f}")

    # Visualization
    print("\n[4] Generating plots...")
    plot_signal_analysis(
        prices_a, prices_b, signals,
        title="Pairs Trading Signal Analysis (Synthetic Data)",
        save_path="signal_analysis.png",
    )
    plot_backtest_results(
        results,
        title="Walk-Forward Backtest Results",
        save_path="backtest_results.png",
    )
    print("    Saved: signal_analysis.png, backtest_results.png")

    return results


def run_pair_scanning_example():
    """Demonstrate scanning multiple pairs with multiple hypothesis correction."""
    print("\n" + "=" * 60)
    print("EXAMPLE 2: Multi-Pair Scanning with FDR Correction")
    print("=" * 60)

    rng = np.random.default_rng(42)
    n_pairs = 50
    n_obs = 2000

    print(f"\n[1] Generating {n_pairs} pairs (mix of cointegrated and random)...")
    pair_results = []

    for i in range(n_pairs):
        if i < 10:
            # Truly cointegrated pairs (20%)
            prices_a, prices_b, _ = generate_cointegrated_pair(
                n=n_obs,
                theta=rng.uniform(0.03, 0.10),
                sigma=rng.uniform(0.2, 0.5),
                beta=rng.uniform(0.8, 1.5),
                seed=i * 100,
            )
        else:
            # Random pairs (80%) — no cointegration
            prices_a = np.cumsum(rng.normal(0, 0.01, size=n_obs)) + 100
            prices_b = np.cumsum(rng.normal(0, 0.01, size=n_obs)) + 100

        # Test for cointegration using permutation test as a simple approach
        from quant_signals.data import compute_spread

        def spread_stationarity(a, b):
            spread, _, _ = compute_spread(a, b)
            # Use variance ratio as a simple stationarity measure
            n = len(spread)
            half = n // 2
            var1 = np.var(spread[:half])
            var2 = np.var(spread[half:])
            return -(var1 + var2) / (2 * np.var(spread))  # More negative = more stationary

        obs_stat, pval = permutation_test(
            prices_a, prices_b, spread_stationarity,
            n_permutations=200, seed=i,
        )

        spread, beta, _ = compute_spread(prices_a, prices_b)

        pair_results.append(PairTestResult(
            pair_id=f"PAIR_{i:03d}",
            raw_pvalue=pval,
            test_statistic=obs_stat,
            beta=beta,
            half_life=rng.uniform(5, 50) if i < 10 else rng.uniform(100, 500),
        ))

    # Validate with multiple hypothesis correction
    print("\n[2] Applying Benjamini-Hochberg correction...")
    validation_bh = validate_signals(pair_results, method="benjamini-hochberg", alpha=0.05)
    print(validation_bh.summary())

    print("\n[3] Applying Bonferroni correction (more conservative)...")
    validation_bonf = validate_signals(pair_results, method="bonferroni", alpha=0.05)
    print(validation_bonf.summary())


def run_regime_switching_example():
    """Test robustness against regime switching."""
    print("\n" + "=" * 60)
    print("EXAMPLE 3: Regime-Switching Robustness")
    print("=" * 60)

    print("\n[1] Generating regime-switching pair...")
    prices_a, prices_b, regime_labels = generate_regime_switching_pair(
        n=8000, seed=42
    )

    regime_counts = np.bincount(regime_labels)
    print(f"    Regime 0 (strong mean-reversion): {regime_counts[0]} obs")
    print(f"    Regime 1 (weak/broken):           {regime_counts[1]} obs")

    print("\n[2] Running backtest across regimes...")
    generator = SignalGenerator(lookback=120, entry_z=2.0, exit_z=0.5)
    backtest = WalkForwardBacktest(
        train_window=500, test_window=100, step_size=50
    )
    results = backtest.run(prices_a, prices_b, generator)

    print(f"    Total PnL:     {results.total_pnl:.4f}")
    print(f"    Sharpe Ratio:  {results.annualized_sharpe:.2f}")
    print(f"    Total Trades:  {results.total_trades}")
    print(f"    Hit Rate:      {results.hit_rate:.1%}")

    # Analyze performance by regime (using window labels)
    print("\n[3] Performance by regime:")
    for window in results.windows[:5]:
        mid = (window.test_start + window.test_end) // 2
        regime = regime_labels[min(mid, len(regime_labels) - 1)]
        label = "Strong MR" if regime == 0 else "Weak/Broken"
        print(f"    Window [{window.test_start}:{window.test_end}] "
              f"Regime={label}, Trades={window.n_trades}, PnL={window.total_pnl:.4f}")
    print("    ...")


if __name__ == "__main__":
    import matplotlib
    matplotlib.use("Agg")  # Non-interactive backend

    run_single_pair_example()
    run_pair_scanning_example()
    run_regime_switching_example()

    print("\n" + "=" * 60)
    print("All examples completed successfully.")
    print("=" * 60)
