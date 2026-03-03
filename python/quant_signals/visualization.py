"""
Visualization utilities for signal analysis and backtest results.
"""

from __future__ import annotations

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from pathlib import Path


def plot_signal_analysis(
    prices_a: np.ndarray,
    prices_b: np.ndarray,
    signal_output,
    title: str = "Signal Analysis",
    save_path: str | Path | None = None,
) -> plt.Figure:
    """
    Plot comprehensive signal analysis: prices, spread, z-scores, and positions.

    Args:
        prices_a: First price series.
        prices_b: Second price series.
        signal_output: SignalOutput from SignalGenerator.
        title: Plot title.
        save_path: If provided, save figure to this path.

    Returns:
        matplotlib Figure.
    """
    fig = plt.figure(figsize=(14, 10))
    gs = gridspec.GridSpec(4, 1, height_ratios=[2, 1.5, 1.5, 0.8], hspace=0.3)

    # Panel 1: Normalized prices
    ax1 = fig.add_subplot(gs[0])
    norm_a = prices_a / prices_a[0] * 100
    norm_b = prices_b / prices_b[0] * 100
    ax1.plot(norm_a, label="Asset A", alpha=0.8, linewidth=0.8)
    ax1.plot(norm_b, label="Asset B", alpha=0.8, linewidth=0.8)
    ax1.set_ylabel("Normalized Price")
    ax1.set_title(title)
    ax1.legend(loc="upper left")
    ax1.grid(alpha=0.3)

    # Panel 2: Spread
    ax2 = fig.add_subplot(gs[1], sharex=ax1)
    ax2.plot(signal_output.spread, color="steelblue", linewidth=0.7)
    ax2.axhline(y=0, color="gray", linestyle="--", alpha=0.5)
    ax2.set_ylabel("Spread")
    ax2.grid(alpha=0.3)

    # Panel 3: Z-scores with entry/exit thresholds
    ax3 = fig.add_subplot(gs[2], sharex=ax1)
    ax3.plot(signal_output.z_scores, color="purple", linewidth=0.7)
    ax3.axhline(y=2.0, color="red", linestyle="--", alpha=0.5, label="Entry")
    ax3.axhline(y=-2.0, color="red", linestyle="--", alpha=0.5)
    ax3.axhline(y=0.5, color="green", linestyle="--", alpha=0.5, label="Exit")
    ax3.axhline(y=-0.5, color="green", linestyle="--", alpha=0.5)
    ax3.axhline(y=0, color="gray", linestyle="-", alpha=0.3)
    ax3.set_ylabel("Z-Score")
    ax3.legend(loc="upper right", fontsize=8)
    ax3.grid(alpha=0.3)

    # Panel 4: Positions
    ax4 = fig.add_subplot(gs[3], sharex=ax1)
    ax4.fill_between(
        range(len(signal_output.positions)),
        signal_output.positions,
        alpha=0.5,
        color="teal",
    )
    ax4.set_ylabel("Position")
    ax4.set_xlabel("Time")
    ax4.set_yticks([-1, 0, 1])
    ax4.set_yticklabels(["Short", "Flat", "Long"])
    ax4.grid(alpha=0.3)

    plt.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    return fig


def plot_backtest_results(
    result,
    title: str = "Walk-Forward Backtest Results",
    save_path: str | Path | None = None,
) -> plt.Figure:
    """
    Plot backtest equity curve and performance metrics.

    Args:
        result: BacktestResult from WalkForwardBacktest.
        title: Plot title.
        save_path: If provided, save figure to this path.

    Returns:
        matplotlib Figure.
    """
    fig, axes = plt.subplots(2, 2, figsize=(14, 8))

    # Equity curve
    ax = axes[0, 0]
    ax.plot(result.equity_curve, color="steelblue", linewidth=1)
    ax.fill_between(
        range(len(result.equity_curve)),
        result.equity_curve,
        alpha=0.2,
        color="steelblue",
    )
    ax.set_title("Equity Curve")
    ax.set_xlabel("Trade #")
    ax.set_ylabel("Cumulative PnL")
    ax.grid(alpha=0.3)

    # Drawdown
    ax = axes[0, 1]
    peak = np.maximum.accumulate(result.equity_curve)
    drawdown = peak - result.equity_curve
    ax.fill_between(range(len(drawdown)), -drawdown, alpha=0.5, color="salmon")
    ax.set_title("Drawdown")
    ax.set_xlabel("Trade #")
    ax.set_ylabel("Drawdown")
    ax.grid(alpha=0.3)

    # PnL distribution
    ax = axes[1, 0]
    pnls = [t.pnl for w in result.windows for t in w.trades]
    if pnls:
        ax.hist(pnls, bins=50, color="steelblue", alpha=0.7, edgecolor="white")
        ax.axvline(x=0, color="red", linestyle="--", alpha=0.5)
        ax.axvline(x=np.mean(pnls), color="green", linestyle="--", alpha=0.7, label=f"Mean={np.mean(pnls):.4f}")
        ax.legend(fontsize=8)
    ax.set_title("PnL Distribution")
    ax.set_xlabel("PnL per Trade")
    ax.set_ylabel("Frequency")
    ax.grid(alpha=0.3)

    # Performance metrics
    ax = axes[1, 1]
    ax.axis("off")
    metrics_text = (
        f"Total PnL: {result.total_pnl:.4f}\n"
        f"Sharpe Ratio: {result.annualized_sharpe:.2f}\n"
        f"Max Drawdown: {result.max_drawdown:.4f}\n"
        f"Calmar Ratio: {result.calmar_ratio:.2f}\n"
        f"Total Trades: {result.total_trades}\n"
        f"Hit Rate: {result.hit_rate:.1%}\n"
        f"Avg Holding Period: {result.avg_holding_period:.1f}\n"
        f"Profit Factor: {result.profit_factor:.2f}"
    )
    ax.text(
        0.1, 0.5, metrics_text,
        transform=ax.transAxes,
        fontsize=12,
        fontfamily="monospace",
        verticalalignment="center",
        bbox=dict(boxstyle="round,pad=0.5", facecolor="lightgray", alpha=0.5),
    )
    ax.set_title("Performance Metrics")

    fig.suptitle(title, fontsize=14, fontweight="bold")
    plt.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    return fig


def plot_pair_scan_results(
    validation_result,
    save_path: str | Path | None = None,
) -> plt.Figure:
    """
    Plot results from scanning multiple pairs.

    Args:
        validation_result: ValidationResult from validate_signals.
        save_path: If provided, save figure to this path.

    Returns:
        matplotlib Figure.
    """
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    results = validation_result.results
    raw_pvals = [r.raw_pvalue for r in results]
    adj_pvals = [r.adjusted_pvalue for r in results if r.adjusted_pvalue is not None]

    # Raw vs adjusted p-values
    ax = axes[0]
    ax.scatter(raw_pvals, adj_pvals, alpha=0.5, s=20, color="steelblue")
    ax.plot([0, 1], [0, 1], "k--", alpha=0.3)
    ax.axhline(y=validation_result.alpha, color="red", linestyle="--", alpha=0.5, label=f"α={validation_result.alpha}")
    ax.set_xlabel("Raw p-value")
    ax.set_ylabel("Adjusted p-value")
    ax.set_title(f"P-value Correction ({validation_result.method})")
    ax.legend()
    ax.grid(alpha=0.3)

    # Half-life distribution of significant pairs
    ax = axes[1]
    sig = [r for r in results if r.rejected]
    nonsig = [r for r in results if not r.rejected]
    if nonsig:
        ax.scatter(
            [r.half_life for r in nonsig],
            [r.raw_pvalue for r in nonsig],
            alpha=0.3, s=20, color="gray", label="Not significant",
        )
    if sig:
        ax.scatter(
            [r.half_life for r in sig],
            [r.raw_pvalue for r in sig],
            alpha=0.7, s=40, color="red", label="Significant",
        )
    ax.axhline(y=validation_result.alpha, color="red", linestyle="--", alpha=0.5)
    ax.set_xlabel("Half-life (periods)")
    ax.set_ylabel("Raw p-value")
    ax.set_title("Pair Characteristics")
    ax.legend()
    ax.grid(alpha=0.3)

    plt.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    return fig
