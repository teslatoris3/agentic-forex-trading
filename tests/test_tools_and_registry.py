import pytest

from agentic_forex.knowledge_graph.kag_retriever import PairContext
from agentic_forex.paper_trading.ledger import PaperLedger
from agentic_forex.tools import market_data_tool, order_tool
from agentic_forex.tools.registry import ToolBox


def test_get_price_history_shape():
    result = market_data_tool.get_price_history("EURUSD", lookback_days=30)
    assert result["pair"] == "EURUSD"
    assert isinstance(result["last_close"], float)
    assert result["sma_20"] is not None
    assert result["sma_50"] is not None
    assert 0.0 <= result["rsi_14"] <= 100.0


def test_place_paper_order_records_to_ledger():
    ledger = PaperLedger()
    order = order_tool.place_paper_order(ledger, pair="EURUSD", side="long", size=2.0, rationale="test")
    assert order["id"] == 1
    assert ledger.open_positions()[0].pair == "EURUSD"


def test_place_paper_order_rejects_invalid_side():
    ledger = PaperLedger()
    with pytest.raises(ValueError):
        order_tool.place_paper_order(ledger, pair="EURUSD", side="sideways", size=1.0, rationale="test")


def test_toolbox_dispatch_unknown_tool_raises():
    box = ToolBox()
    with pytest.raises(ValueError):
        box.dispatch("not_a_real_tool", pair="EURUSD")


def test_toolbox_dispatch_without_kag_retriever_returns_error_dict():
    box = ToolBox(kag_retriever=None)
    result = box.dispatch("query_knowledge_graph", pair="EURUSD")
    assert "error" in result


def test_toolbox_dispatch_without_rag_retriever_returns_error_dict():
    box = ToolBox(rag_retriever=None)
    result = box.dispatch("search_market_commentary", query="fed rate decision")
    assert "error" in result


class _FakeKagRetriever:
    def pair_context(self, pair: str) -> PairContext:
        return PairContext(
            symbol=pair,
            base_currency=pair[:3],
            quote_currency=pair[3:],
            active_sessions=["London"],
            macro_drivers=[
                {"name": "Test Driver", "description": "desc", "weight": 0.5, "direction": 1}
            ],
            correlated_pairs=[{"symbol": "GBPUSD", "coefficient": 0.8}],
        )


def test_toolbox_dispatch_query_knowledge_graph_with_fake_retriever():
    box = ToolBox(kag_retriever=_FakeKagRetriever())
    result = box.dispatch("query_knowledge_graph", pair="EURUSD")
    assert "EURUSD" in result
    assert "Test Driver" in result
    assert "GBPUSD" in result


def test_toolbox_dispatch_run_backtest_shape():
    box = ToolBox()
    result = box.dispatch("run_backtest", pair="EURUSD")
    assert set(result) == {
        "pair",
        "fast_window",
        "slow_window",
        "num_trades",
        "win_rate_pct",
        "total_return_pct",
        "sharpe",
    }
