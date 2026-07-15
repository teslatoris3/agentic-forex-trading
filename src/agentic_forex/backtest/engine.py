"""A small, dependency-light vectorized-in-spirit SMA-crossover backtest.

This exists so the agent can validate a thesis ("SMA20 just crossed above
SMA50 on EURUSD") against the pair's own history before committing to a
trade, rather than reasoning about it purely qualitatively.
"""
from __future__ import annotations

from dataclasses import dataclass

from agentic_forex.backtest.metrics import sharpe_ratio, total_return, win_rate
from agentic_forex.data import load_ohlcv, simple_moving_average


@dataclass
class BacktestResult:
    pair: str
    fast_window: int
    slow_window: int
    num_trades: int
    win_rate_pct: float
    total_return_pct: float
    sharpe: float

    def as_dict(self) -> dict:
        return {
            "pair": self.pair,
            "fast_window": self.fast_window,
            "slow_window": self.slow_window,
            "num_trades": self.num_trades,
            "win_rate_pct": round(self.win_rate_pct, 1),
            "total_return_pct": round(self.total_return_pct, 2),
            "sharpe": round(self.sharpe, 2),
        }


def run_sma_crossover_backtest(pair: str, fast_window: int = 20, slow_window: int = 50) -> BacktestResult:
    """Long when fast SMA is above slow SMA, flat otherwise; enter/exit at
    next day's close. Returns aggregate stats over the sample history."""
    candles = load_ohlcv(pair)
    fast = simple_moving_average(candles, fast_window)
    slow = simple_moving_average(candles, slow_window)

    trade_returns: list[float] = []
    in_position = False
    entry_price = 0.0

    for i in range(1, len(candles)):
        if fast[i] is None or slow[i] is None:
            continue
        bullish = fast[i] > slow[i]

        if bullish and not in_position:
            in_position = True
            entry_price = candles[i].close
        elif not bullish and in_position:
            exit_price = candles[i].close
            trade_returns.append((exit_price - entry_price) / entry_price * 100)
            in_position = False

    if in_position:
        trade_returns.append((candles[-1].close - entry_price) / entry_price * 100)

    return BacktestResult(
        pair=pair,
        fast_window=fast_window,
        slow_window=slow_window,
        num_trades=len(trade_returns),
        win_rate_pct=win_rate(trade_returns),
        total_return_pct=total_return(trade_returns),
        sharpe=sharpe_ratio(trade_returns),
    )
