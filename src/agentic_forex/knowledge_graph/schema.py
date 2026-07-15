"""Graph schema + seed domain knowledge for the forex knowledge graph.

This is deliberately *static domain knowledge* (macro relationships,
correlations, session behaviour) rather than live tick data — OHLCV lives in
`agentic_forex.data`, news/commentary lives in the RAG store. The graph is
what the agent walks to answer "why" questions the other two stores can't:
causal/relational context.

Node labels: Currency, CurrencyPair, MacroDriver, TradingSession
Relationship types: HAS_BASE, HAS_QUOTE, CORRELATES_WITH, DRIVEN_BY,
                     INFLUENCES, ACTIVE_DURING
"""
from __future__ import annotations

CURRENCIES = ["USD", "EUR", "GBP", "JPY", "AUD"]

CURRENCY_PAIRS = {
    "EURUSD": {"base": "EUR", "quote": "USD"},
    "GBPUSD": {"base": "GBP", "quote": "USD"},
    "USDJPY": {"base": "USD", "quote": "JPY"},
    "AUDUSD": {"base": "AUD", "quote": "USD"},
}

TRADING_SESSIONS = {
    "Tokyo": {"open_utc": "00:00", "close_utc": "09:00"},
    "London": {"open_utc": "07:00", "close_utc": "16:00"},
    "New York": {"open_utc": "12:00", "close_utc": "21:00"},
}

# Which session each pair is most actively traded during.
PAIR_ACTIVE_SESSIONS = {
    "EURUSD": ["London", "New York"],
    "GBPUSD": ["London", "New York"],
    "USDJPY": ["Tokyo", "New York"],
    "AUDUSD": ["Tokyo"],
}

MACRO_DRIVERS = {
    "Fed Funds Rate": "US Federal Reserve policy rate; primary USD strength driver.",
    "ECB Deposit Rate": "European Central Bank policy rate; primary EUR strength driver.",
    "BoE Bank Rate": "Bank of England policy rate; primary GBP strength driver.",
    "BoJ Policy Rate": "Bank of Japan policy rate; historically near-zero, high sensitivity to any shift.",
    "RBA Cash Rate": "Reserve Bank of Australia policy rate; primary AUD strength driver.",
    "Global Risk Sentiment": "Broad risk-on/risk-off flow; drives safe-haven (USD, JPY) vs. risk (AUD, GBP) demand.",
    "US CPI": "US inflation print; shifts Fed rate expectations, high-impact USD driver.",
    "China PMI": "Chinese manufacturing activity; primary demand proxy for AUD given trade linkage.",
}

# (driver, currency, direction) direction: +1 strengthens currency, -1 weakens it
DRIVER_INFLUENCES = [
    ("Fed Funds Rate", "USD", 1),
    ("US CPI", "USD", 1),
    ("ECB Deposit Rate", "EUR", 1),
    ("BoE Bank Rate", "GBP", 1),
    ("BoJ Policy Rate", "JPY", 1),
    ("RBA Cash Rate", "AUD", 1),
    ("China PMI", "AUD", 1),
    ("Global Risk Sentiment", "USD", 1),   # risk-off -> USD safe haven bid
    ("Global Risk Sentiment", "JPY", 1),   # risk-off -> JPY safe haven bid
    ("Global Risk Sentiment", "AUD", -1),  # risk-off -> AUD sold
    ("Global Risk Sentiment", "GBP", -1),
]

# Which macro drivers move a given pair, and how strongly (0-1 weight).
PAIR_DRIVERS = {
    "EURUSD": [("Fed Funds Rate", 0.5), ("ECB Deposit Rate", 0.5), ("US CPI", 0.3)],
    "GBPUSD": [("Fed Funds Rate", 0.4), ("BoE Bank Rate", 0.5), ("Global Risk Sentiment", 0.3)],
    "USDJPY": [("Fed Funds Rate", 0.5), ("BoJ Policy Rate", 0.5), ("Global Risk Sentiment", 0.4)],
    "AUDUSD": [("RBA Cash Rate", 0.4), ("China PMI", 0.4), ("Global Risk Sentiment", 0.4)],
}

# Historical cross-pair correlation (illustrative, sample-project values, not
# fitted from live data). coefficient in [-1, 1].
PAIR_CORRELATIONS = [
    ("EURUSD", "GBPUSD", 0.82),
    ("EURUSD", "AUDUSD", 0.55),
    ("EURUSD", "USDJPY", -0.35),
    ("GBPUSD", "AUDUSD", 0.48),
    ("USDJPY", "AUDUSD", -0.20),
]
