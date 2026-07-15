"""Binds tool implementations to shared dependencies and exposes the
Anthropic-format tool schemas the orchestrator hands to the model."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from agentic_forex.knowledge_graph.kag_retriever import KagRetriever
from agentic_forex.paper_trading.ledger import PaperLedger
from agentic_forex.rag.retriever import RagRetriever
from agentic_forex.tools import backtest_tool, graph_tool, market_data_tool, order_tool, rag_tool

TOOL_SCHEMAS: list[dict] = [
    {
        "name": "get_price_history",
        "description": (
            "Get recent price action for a currency pair from the sample OHLCV "
            "store: last close, % change over a lookback window, SMA20, SMA50, "
            "and RSI14."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "pair": {"type": "string", "description": "Currency pair symbol, e.g. EURUSD"},
                "lookback_days": {
                    "type": "integer",
                    "description": "Number of recent trading days to summarize % change over.",
                    "default": 30,
                },
            },
            "required": ["pair"],
        },
    },
    {
        "name": "query_knowledge_graph",
        "description": (
            "Query the Neo4j forex knowledge graph (KAG) for structured domain "
            "facts about a currency pair: which macro drivers move it and in "
            "which direction, which trading session it's most active in, and "
            "which other pairs it's historically correlated with."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "pair": {"type": "string", "description": "Currency pair symbol, e.g. EURUSD"},
            },
            "required": ["pair"],
        },
    },
    {
        "name": "search_market_commentary",
        "description": (
            "Search a corpus of market commentary / macro notes (RAG) for "
            "passages relevant to a free-text query, e.g. a macro theme or "
            "currency pair."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "Free-text search query."},
                "top_k": {"type": "integer", "description": "Number of passages to return.", "default": 3},
            },
            "required": ["query"],
        },
    },
    {
        "name": "run_backtest",
        "description": (
            "Run an SMA-crossover backtest for a currency pair over its sample "
            "history to sanity-check a directional thesis. Returns number of "
            "trades, win rate, total return, and Sharpe ratio."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "pair": {"type": "string", "description": "Currency pair symbol, e.g. EURUSD"},
                "fast_window": {"type": "integer", "default": 20},
                "slow_window": {"type": "integer", "default": 50},
            },
            "required": ["pair"],
        },
    },
    {
        "name": "place_paper_order",
        "description": (
            "Commit to a trade thesis by placing a simulated paper order. Use "
            "only after gathering price, knowledge-graph, and commentary "
            "context, and ideally after validating with a backtest."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "pair": {"type": "string"},
                "side": {"type": "string", "enum": ["long", "short"]},
                "size": {"type": "number", "description": "Position size in lots (illustrative)."},
                "rationale": {"type": "string", "description": "Short justification citing gathered evidence."},
            },
            "required": ["pair", "side", "size", "rationale"],
        },
    },
]


@dataclass
class ToolBox:
    """Holds the (possibly unavailable) shared dependencies each tool needs."""

    kag_retriever: KagRetriever | None = None
    rag_retriever: RagRetriever | None = None
    ledger: PaperLedger = field(default_factory=PaperLedger)

    def dispatch(self, name: str, **kwargs: Any) -> Any:
        if name == "get_price_history":
            return market_data_tool.get_price_history(**kwargs)

        if name == "query_knowledge_graph":
            if self.kag_retriever is None:
                return {"error": "Knowledge graph unavailable: Neo4j is not connected."}
            return graph_tool.query_knowledge_graph(self.kag_retriever, **kwargs)

        if name == "search_market_commentary":
            if self.rag_retriever is None:
                return {"error": "RAG store unavailable: vector index has not been built."}
            return rag_tool.search_market_commentary(self.rag_retriever, **kwargs)

        if name == "run_backtest":
            return backtest_tool.run_backtest(**kwargs)

        if name == "place_paper_order":
            return order_tool.place_paper_order(self.ledger, **kwargs)

        raise ValueError(f"Unknown tool: {name!r}")
