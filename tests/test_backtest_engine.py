from datetime import date, timedelta

from agentic_forex.backtest.engine import run_sma_crossover_backtest
from agentic_forex.data.sample_data import Candle


def _make_candles(closes: list[float]) -> list[Candle]:
    start = date(2026, 1, 1)
    return [
        Candle(
            pair="TEST",
            day=start + timedelta(days=i),
            open=c,
            high=c * 1.001,
            low=c * 0.999,
            close=c,
            volume=1000,
        )
        for i, c in enumerate(closes)
    ]


def test_uptrend_produces_a_profitable_long_trade(monkeypatch):
    # Flat for the first 60 days (keeps SMA20/50 close together), then a
    # clean sustained uptrend that should trigger and hold a long SMA crossover.
    closes = [1.0] * 60 + [1.0 + 0.01 * i for i in range(1, 61)]
    candles = _make_candles(closes)

    monkeypatch.setattr("agentic_forex.backtest.engine.load_ohlcv", lambda pair: candles)

    result = run_sma_crossover_backtest("TEST", fast_window=10, slow_window=30)
    assert result.num_trades >= 1
    assert result.total_return_pct > 0
    assert result.win_rate_pct == 100.0


def test_flat_series_produces_no_trades(monkeypatch):
    candles = _make_candles([1.0] * 80)
    monkeypatch.setattr("agentic_forex.backtest.engine.load_ohlcv", lambda pair: candles)

    result = run_sma_crossover_backtest("TEST", fast_window=10, slow_window=30)
    assert result.num_trades == 0
    assert result.total_return_pct == 0.0
