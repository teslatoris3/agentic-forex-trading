"""Tool: price history + indicators from the sample OHLCV store."""
from __future__ import annotations

from agentic_forex.data import load_ohlcv, rsi, simple_moving_average


def get_price_history(pair: str, lookback_days: int = 30) -> dict:
    """Return the latest close, recent % change, and SMA20/50 + RSI14,
    computed over the full sample history so indicators are warmed up."""
    candles = load_ohlcv(pair)
    if not candles:
        return {"error": f"No sample data available for {pair!r}"}

    sma20 = simple_moving_average(candles, 20)
    sma50 = simple_moving_average(candles, 50)
    rsi14 = rsi(candles, 14)

    window = candles[-lookback_days:]
    pct_change = (
        (window[-1].close - window[0].close) / window[0].close * 100 if len(window) > 1 else 0.0
    )
    last = candles[-1]

    return {
        "pair": pair,
        "as_of": last.day.isoformat(),
        "last_close": round(last.close, 5),
        "pct_change_over_window": round(pct_change, 2),
        "window_days": len(window),
        "sma_20": round(sma20[-1], 5) if sma20[-1] is not None else None,
        "sma_50": round(sma50[-1], 5) if sma50[-1] is not None else None,
        "rsi_14": round(rsi14[-1], 1) if rsi14[-1] is not None else None,
    }
