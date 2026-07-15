import pytest

from agentic_forex.data import PAIRS, load_ohlcv, rsi, simple_moving_average


def test_load_ohlcv_has_no_weekend_candles():
    for pair in PAIRS:
        candles = load_ohlcv(pair)
        assert len(candles) > 100
        assert all(c.day.weekday() < 5 for c in candles)


def test_load_ohlcv_prices_are_positive():
    candles = load_ohlcv("EURUSD")
    assert all(c.low <= c.open <= c.high for c in candles)
    assert all(c.low <= c.close <= c.high for c in candles)
    assert all(c.close > 0 for c in candles)


def test_simple_moving_average_pads_with_none_then_computes():
    candles = load_ohlcv("EURUSD")
    sma = simple_moving_average(candles, window=20)
    assert len(sma) == len(candles)
    assert all(v is None for v in sma[:19])
    assert sma[19] is not None
    expected = sum(c.close for c in candles[:20]) / 20
    assert sma[19] == pytest.approx(expected)


def test_rsi_is_bounded_between_0_and_100():
    candles = load_ohlcv("EURUSD")
    values = rsi(candles, window=14)
    assert len(values) == len(candles)
    for v in values:
        if v is not None:
            assert 0.0 <= v <= 100.0
