"""Tool: run a backtest to sanity-check a thesis against historical price action."""
from __future__ import annotations

from agentic_forex.backtest.engine import run_sma_crossover_backtest


def run_backtest(pair: str, fast_window: int = 20, slow_window: int = 50) -> dict:
    result = run_sma_crossover_backtest(pair, fast_window=fast_window, slow_window=slow_window)
    return result.as_dict()
