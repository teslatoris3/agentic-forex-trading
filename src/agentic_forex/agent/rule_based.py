"""Deterministic tool-calling fallback used when no ANTHROPIC_API_KEY is
configured, so the demo and test suite run with zero API cost. Calls the
same tools an LLM would, in a fixed order, and applies a simple rule to
turn the gathered evidence into a thesis.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from agentic_forex.tools.registry import ToolBox


def _as_text(tool_output: Any) -> str:
    """Tools return a dict with an "error" key when a dependency (Neo4j,
    the RAG index) isn't available; render that the same as normal text
    output instead of leaking a dict into the thesis string."""
    if isinstance(tool_output, str):
        return tool_output
    if isinstance(tool_output, dict) and "error" in tool_output:
        return tool_output["error"]
    return str(tool_output)


@dataclass
class ToolCallRecord:
    name: str
    input: dict
    output: Any


def run_rule_based_agent(pair: str, toolbox: ToolBox) -> tuple[str, list[ToolCallRecord]]:
    trace: list[ToolCallRecord] = []

    price = toolbox.dispatch("get_price_history", pair=pair)
    trace.append(ToolCallRecord("get_price_history", {"pair": pair}, price))
    if "error" in price:
        return f"Cannot analyze {pair}: {price['error']}", trace

    graph_context = toolbox.dispatch("query_knowledge_graph", pair=pair)
    trace.append(ToolCallRecord("query_knowledge_graph", {"pair": pair}, graph_context))

    query = f"{pair} macro outlook drivers"
    commentary = toolbox.dispatch("search_market_commentary", query=query, top_k=3)
    trace.append(ToolCallRecord("search_market_commentary", {"query": query, "top_k": 3}, commentary))

    backtest = toolbox.dispatch("run_backtest", pair=pair)
    trace.append(ToolCallRecord("run_backtest", {"pair": pair}, backtest))

    sma20, sma50, rsi14 = price.get("sma_20"), price.get("sma_50"), price.get("rsi_14")
    if sma20 is not None and sma50 is not None and sma20 != sma50:
        trend = "bullish" if sma20 > sma50 else "bearish"
    else:
        trend = "neutral"

    profitable = backtest["total_return_pct"] > 0 and backtest["win_rate_pct"] >= 50

    direction = "flat"
    if trend == "bullish" and profitable and (rsi14 is None or rsi14 < 75):
        direction = "long"
    elif trend == "bearish" and profitable and (rsi14 is None or rsi14 > 25):
        direction = "short"

    lines = [
        f"Trade thesis for {pair}: {direction.upper()}",
        "",
        f"Price action: last close {price['last_close']} "
        f"({price['pct_change_over_window']:+.2f}% over {price['window_days']}d); "
        f"SMA20={price['sma_20']}, SMA50={price['sma_50']}, RSI14={price['rsi_14']} -> trend is {trend}.",
        "",
        f"Backtest (SMA{backtest['fast_window']}/{backtest['slow_window']} crossover, "
        f"{backtest['num_trades']} historical trades): win rate {backtest['win_rate_pct']}%, "
        f"total return {backtest['total_return_pct']}%, Sharpe {backtest['sharpe']}.",
        "",
        _as_text(graph_context),
        "",
        _as_text(commentary),
        "",
    ]

    if direction != "flat":
        rationale = (
            f"{trend} SMA20/SMA50 trend, confirmed profitable historically "
            f"(win rate {backtest['win_rate_pct']}%, {backtest['num_trades']} trades)."
        )
        order = toolbox.dispatch("place_paper_order", pair=pair, side=direction, size=1.0, rationale=rationale)
        trace.append(
            ToolCallRecord(
                "place_paper_order",
                {"pair": pair, "side": direction, "size": 1.0, "rationale": rationale},
                order,
            )
        )
        lines.append(f"Placed simulated paper order #{order['id']}: {direction} {pair}, size 1.0.")
        if isinstance(graph_context, str):
            risk = (
                "a reversal in the dominant macro driver, or a breakdown in the pair's "
                "historical correlations (see knowledge-graph facts above)"
            )
        else:
            risk = "an unmodelled macro or correlation shift (the knowledge graph was unavailable for this run)"
        lines.append(f"Key risk: {risk} would invalidate this thesis.")
    else:
        lines.append(
            "Staying flat: trend, RSI, and backtest performance don't consistently line up, "
            "so there's no confirmed edge to trade."
        )

    return "\n".join(lines), trace
