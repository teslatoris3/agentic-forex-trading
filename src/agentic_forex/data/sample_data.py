"""Deterministic synthetic OHLCV generator + loader for sample data.

Real projects would swap this module for a live feed (Dukascopy, MetaTrader,
a broker API, ...). Here we generate a reproducible random walk so the whole
pipeline (graph, RAG, agent, backtest) runs offline with no external data
dependency.
"""
from __future__ import annotations

import csv
import random
from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path

from agentic_forex.config import SAMPLE_DATA_DIR

PAIRS = {
    "EURUSD": {"start": 1.0800, "vol": 0.0035, "seed": 1},
    "GBPUSD": {"start": 1.2650, "vol": 0.0045, "seed": 2},
    "USDJPY": {"start": 149.50, "vol": 0.45, "seed": 3},
    "AUDUSD": {"start": 0.6550, "vol": 0.0040, "seed": 4},
}

# Correlation used only to keep the synthetic series *plausibly* related to
# each other, mirroring real macro relationships used later in the graph.
DXY_PROXY_WEIGHT = {  # positive => pair tends to move opposite to a stronger USD
    "EURUSD": -1.0,
    "GBPUSD": -0.8,
    "USDJPY": 1.0,
    "AUDUSD": -0.6,
}


@dataclass
class Candle:
    pair: str
    day: date
    open: float
    high: float
    low: float
    close: float
    volume: int


def _csv_path(pair: str) -> Path:
    return SAMPLE_DATA_DIR / f"{pair.lower()}_daily.csv"


def generate_sample_ohlcv(n_days: int = 250) -> None:
    """Generate synthetic daily OHLCV CSVs for every pair in PAIRS."""
    SAMPLE_DATA_DIR.mkdir(parents=True, exist_ok=True)
    start_day = date.today() - timedelta(days=n_days)

    # Shared USD-strength factor so pairs move with plausible cross-correlation.
    usd_rng = random.Random(0)
    usd_factor = [usd_rng.gauss(0, 1) for _ in range(n_days)]

    for pair, cfg in PAIRS.items():
        rng = random.Random(cfg["seed"])
        price = cfg["start"]
        rows: list[Candle] = []
        for i in range(n_days):
            day = start_day + timedelta(days=i)
            if day.weekday() >= 5:  # skip weekends, forex convention
                continue
            drift = DXY_PROXY_WEIGHT[pair] * usd_factor[i] * cfg["vol"] * 0.4
            shock = rng.gauss(0, cfg["vol"])
            change = drift + shock
            open_ = price
            close = max(price + change, 0.0001)
            high = max(open_, close) + abs(rng.gauss(0, cfg["vol"] * 0.3))
            low = min(open_, close) - abs(rng.gauss(0, cfg["vol"] * 0.3))
            volume = rng.randint(50_000, 250_000)
            rows.append(Candle(pair, day, open_, high, low, close, volume))
            price = close

        with _csv_path(pair).open("w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["date", "open", "high", "low", "close", "volume"])
            for c in rows:
                writer.writerow(
                    [c.day.isoformat(), f"{c.open:.5f}", f"{c.high:.5f}", f"{c.low:.5f}", f"{c.close:.5f}", c.volume]
                )


def load_ohlcv(pair: str) -> list[Candle]:
    """Load OHLCV candles for `pair`, generating sample data if missing."""
    path = _csv_path(pair)
    if not path.exists():
        generate_sample_ohlcv()
    if not path.exists():
        raise ValueError(f"No sample data for pair {pair!r}. Known pairs: {sorted(PAIRS)}")

    candles: list[Candle] = []
    with path.open() as f:
        for row in csv.DictReader(f):
            candles.append(
                Candle(
                    pair=pair,
                    day=date.fromisoformat(row["date"]),
                    open=float(row["open"]),
                    high=float(row["high"]),
                    low=float(row["low"]),
                    close=float(row["close"]),
                    volume=int(row["volume"]),
                )
            )
    return candles


def simple_moving_average(candles: list[Candle], window: int) -> list[float | None]:
    closes = [c.close for c in candles]
    out: list[float | None] = []
    for i in range(len(closes)):
        if i + 1 < window:
            out.append(None)
        else:
            out.append(sum(closes[i + 1 - window : i + 1]) / window)
    return out


def rsi(candles: list[Candle], window: int = 14) -> list[float | None]:
    closes = [c.close for c in candles]
    out: list[float | None] = [None] * len(closes)
    if len(closes) <= window:
        return out
    gains, losses = [], []
    for i in range(1, len(closes)):
        delta = closes[i] - closes[i - 1]
        gains.append(max(delta, 0.0))
        losses.append(max(-delta, 0.0))
    for i in range(window, len(closes)):
        avg_gain = sum(gains[i - window : i]) / window
        avg_loss = sum(losses[i - window : i]) / window
        if avg_loss == 0:
            out[i] = 100.0
        else:
            rs = avg_gain / avg_loss
            out[i] = 100 - (100 / (1 + rs))
    return out
