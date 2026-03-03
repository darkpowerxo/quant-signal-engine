"""
Walk-forward backtesting engine.

Implements proper out-of-sample validation with train/test separation,
avoiding the most common pitfall in quantitative research: look-ahead bias.
"""

from __future__ import annotations

import numpy as np
from dataclasses import dataclass, field


@dataclass
class TradeResult:
    """Result of a single trade."""

    entry_idx: int
    exit_idx: int
    entry_spread: float
    exit_spread: float
    pnl: float
    holding_period: int
    direction: int  # +1 long, -1 short


@dataclass
class WindowResult:
    """Result from a single walk-forward window."""

    train_start: int
    train_end: int
    test_start: int
    test_end: int
    trades: list[TradeResult]
    total_pnl: float
    sharpe: float
    hit_rate: float
    n_trades: int
    diagnostics: dict = field(default_factory=dict)


@dataclass
class BacktestResult:
    """Aggregate result from walk-forward backtest."""

    windows: list[WindowResult]
    equity_curve: np.ndarray
    total_pnl: float
    annualized_sharpe: float
    max_drawdown: float
    calmar_ratio: float
    total_trades: int
    hit_rate: float
    avg_holding_period: float
    profit_factor: float


class WalkForwardBacktest:
    """
    Walk-forward backtester with proper train/test separation.

    For each window:
    1. Train: Estimate hedge ratio and O-U parameters on training data.
    2. Test: Apply the fitted model to out-of-sample data and record trades.
    3. Roll: Advance the window by step_size.

    This ensures all parameter estimation uses only past data,
    preventing look-ahead bias.

    Args:
        train_window: Number of observations for training.
        test_window: Number of observations for testing.
        step_size: Number of observations to advance between windows.
        transaction_cost: Cost per trade (as fraction of spread).
    """

    def __init__(
        self,
        train_window: int = 500,
        test_window: int = 100,
        step_size: int = 50,
        transaction_cost: float = 0.001,
    ):
        self.train_window = train_window
        self.test_window = test_window
        self.step_size = step_size
        self.transaction_cost = transaction_cost

    def run(
        self,
        prices_a: np.ndarray,
        prices_b: np.ndarray,
        signal_generator,
    ) -> BacktestResult:
        """
        Run walk-forward backtest.

        Args:
            prices_a: First price series.
            prices_b: Second price series.
            signal_generator: SignalGenerator instance.

        Returns:
            BacktestResult with detailed performance metrics.
        """
        n = len(prices_a)
        assert n == len(prices_b)

        total_window = self.train_window + self.test_window
        windows: list[WindowResult] = []
        all_pnls: list[float] = []

        start = 0
        while start + total_window <= n:
            train_end = start + self.train_window
            test_end = train_end + self.test_window

            # Train: fit model on training data
            train_a = prices_a[start:train_end]
            train_b = prices_b[start:train_end]

            # Generate signals on train data to estimate parameters
            train_signals = signal_generator.generate(train_a, train_b)

            # Test: apply fitted parameters to test data
            # Use the hedge ratio from training for out-of-sample spread
            test_a = prices_a[train_end:test_end]
            test_b = prices_b[train_end:test_end]
            test_spread = test_b - train_signals.beta * test_a - train_signals.intercept

            # Compute z-scores using training statistics for normalization
            train_spread = train_signals.spread
            train_mean = train_spread[-signal_generator.lookback:].mean()
            train_std = train_spread[-signal_generator.lookback:].std()

            if train_std < 1e-15:
                start += self.step_size
                continue

            test_z = (test_spread - train_mean) / train_std

            # Generate trades from z-score signals
            trades = self._execute_trades(
                test_z, test_spread, signal_generator.entry_z, signal_generator.exit_z
            )

            # Compute window metrics
            trade_pnls = [t.pnl for t in trades]
            total_pnl = sum(trade_pnls)
            all_pnls.extend(trade_pnls)

            n_trades = len(trades)
            hit_rate = (
                sum(1 for p in trade_pnls if p > 0) / n_trades if n_trades > 0 else 0.0
            )

            # Daily PnL for Sharpe computation
            daily_pnl = self._compute_daily_pnl(test_z, test_spread, signal_generator)
            sharpe = self._sharpe_ratio(daily_pnl)

            window_result = WindowResult(
                train_start=start,
                train_end=train_end,
                test_start=train_end,
                test_end=test_end,
                trades=trades,
                total_pnl=total_pnl,
                sharpe=sharpe,
                hit_rate=hit_rate,
                n_trades=n_trades,
                diagnostics=train_signals.diagnostics,
            )
            windows.append(window_result)

            start += self.step_size

        # Aggregate results
        return self._aggregate_results(windows, all_pnls, n)

    def _execute_trades(
        self,
        z_scores: np.ndarray,
        spread: np.ndarray,
        entry_z: float,
        exit_z: float,
    ) -> list[TradeResult]:
        """Execute trades based on z-score crossings."""
        trades: list[TradeResult] = []
        position = 0  # 0 = flat, 1 = long, -1 = short
        entry_idx = 0
        entry_spread = 0.0

        for i in range(len(z_scores)):
            z = z_scores[i]

            if position == 0:
                if z > entry_z:
                    position = -1  # Short spread
                    entry_idx = i
                    entry_spread = spread[i]
                elif z < -entry_z:
                    position = 1  # Long spread
                    entry_idx = i
                    entry_spread = spread[i]
            elif position == 1 and z > -exit_z:
                # Exit long
                pnl = (spread[i] - entry_spread) - 2 * self.transaction_cost
                trades.append(TradeResult(
                    entry_idx=entry_idx,
                    exit_idx=i,
                    entry_spread=entry_spread,
                    exit_spread=spread[i],
                    pnl=pnl,
                    holding_period=i - entry_idx,
                    direction=1,
                ))
                position = 0
            elif position == -1 and z < exit_z:
                # Exit short
                pnl = (entry_spread - spread[i]) - 2 * self.transaction_cost
                trades.append(TradeResult(
                    entry_idx=entry_idx,
                    exit_idx=i,
                    entry_spread=entry_spread,
                    exit_spread=spread[i],
                    pnl=pnl,
                    holding_period=i - entry_idx,
                    direction=-1,
                ))
                position = 0

        return trades

    def _compute_daily_pnl(
        self,
        z_scores: np.ndarray,
        spread: np.ndarray,
        signal_generator,
    ) -> np.ndarray:
        """Compute daily mark-to-market PnL."""
        n = len(spread)
        daily_pnl = np.zeros(n)
        position = 0

        for i in range(1, n):
            z = z_scores[i]
            if position == 0:
                if z > signal_generator.entry_z:
                    position = -1
                elif z < -signal_generator.entry_z:
                    position = 1
            elif position == 1 and z > -signal_generator.exit_z:
                position = 0
            elif position == -1 and z < signal_generator.exit_z:
                position = 0

            daily_pnl[i] = position * (spread[i] - spread[i - 1])

        return daily_pnl

    @staticmethod
    def _sharpe_ratio(pnl: np.ndarray, periods_per_year: float = 252.0) -> float:
        """Annualized Sharpe ratio."""
        if len(pnl) < 2 or pnl.std() < 1e-15:
            return 0.0
        return float(pnl.mean() / pnl.std() * np.sqrt(periods_per_year))

    def _aggregate_results(
        self,
        windows: list[WindowResult],
        all_pnls: list[float],
        n: int,
    ) -> BacktestResult:
        """Aggregate per-window results into overall metrics."""
        # Build equity curve from cumulative PnL
        equity_curve = np.cumsum(all_pnls) if all_pnls else np.array([0.0])

        total_pnl = sum(all_pnls)
        total_trades = len(all_pnls)

        # Annualized Sharpe from all trade PnLs
        if total_trades > 1:
            pnl_arr = np.array(all_pnls)
            sharpe = float(pnl_arr.mean() / pnl_arr.std() * np.sqrt(252)) if pnl_arr.std() > 0 else 0.0
        else:
            sharpe = 0.0

        # Max drawdown
        if len(equity_curve) > 0:
            peak = np.maximum.accumulate(equity_curve)
            drawdown = peak - equity_curve
            max_drawdown = float(drawdown.max()) if len(drawdown) > 0 else 0.0
        else:
            max_drawdown = 0.0

        # Calmar ratio
        calmar = total_pnl / max_drawdown if max_drawdown > 0 else 0.0

        # Hit rate
        hit_rate = sum(1 for p in all_pnls if p > 0) / total_trades if total_trades > 0 else 0.0

        # Average holding period
        all_trades = [t for w in windows for t in w.trades]
        avg_hp = (
            np.mean([t.holding_period for t in all_trades]) if all_trades else 0.0
        )

        # Profit factor
        gross_profit = sum(p for p in all_pnls if p > 0)
        gross_loss = abs(sum(p for p in all_pnls if p < 0))
        profit_factor = gross_profit / gross_loss if gross_loss > 0 else float("inf")

        return BacktestResult(
            windows=windows,
            equity_curve=equity_curve,
            total_pnl=total_pnl,
            annualized_sharpe=sharpe,
            max_drawdown=max_drawdown,
            calmar_ratio=calmar,
            total_trades=total_trades,
            hit_rate=hit_rate,
            avg_holding_period=float(avg_hp),
            profit_factor=profit_factor,
        )
