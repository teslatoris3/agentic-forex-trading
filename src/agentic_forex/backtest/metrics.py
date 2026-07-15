"""Simple performance metrics for a sequence of trade returns."""
from __future__ import annotations

import math


def total_return(trade_returns: list[float]) -> float:
    """Compound % return from a sequence of per-trade % returns."""
    equity = 1.0
    for r in trade_returns:
        equity *= 1 + r / 100
    return (equity - 1) * 100


def win_rate(trade_returns: list[float]) -> float:
    if not trade_returns:
        return 0.0
    wins = sum(1 for r in trade_returns if r > 0)
    return wins / len(trade_returns) * 100


def sharpe_ratio(trade_returns: list[float]) -> float:
    """Unannualized Sharpe over the trade sequence (mean / stdev of per-trade returns)."""
    if len(trade_returns) < 2:
        return 0.0
    mean = sum(trade_returns) / len(trade_returns)
    variance = sum((r - mean) ** 2 for r in trade_returns) / (len(trade_returns) - 1)
    stdev = math.sqrt(variance)
    if stdev == 0:
        return 0.0
    return mean / stdev
