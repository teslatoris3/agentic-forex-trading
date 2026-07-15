from agentic_forex.agent.rule_based import run_rule_based_agent


class FakeToolBox:
    """Duck-types ToolBox.dispatch so the rule-based agent's decision logic
    can be tested against controlled tool outputs, independent of the real
    sample data / Neo4j / RAG store."""

    def __init__(self, price: dict, backtest: dict, graph_context: object = "graph facts", commentary="commentary"):
        self.price = price
        self.backtest = backtest
        self.graph_context = graph_context
        self.commentary = commentary
        self.orders: list[dict] = []

    def dispatch(self, name: str, **kwargs):
        if name == "get_price_history":
            return self.price
        if name == "query_knowledge_graph":
            return self.graph_context
        if name == "search_market_commentary":
            return self.commentary
        if name == "run_backtest":
            return self.backtest
        if name == "place_paper_order":
            order = {"id": len(self.orders) + 1, **kwargs}
            self.orders.append(order)
            return order
        raise ValueError(name)


BULLISH_PRICE = {
    "pair": "EURUSD",
    "last_close": 1.10,
    "pct_change_over_window": 2.5,
    "window_days": 30,
    "sma_20": 1.10,
    "sma_50": 1.08,
    "rsi_14": 60.0,
}
BEARISH_PRICE = {**BULLISH_PRICE, "sma_20": 1.08, "sma_50": 1.10, "rsi_14": 40.0}
PROFITABLE_BACKTEST = {
    "pair": "EURUSD",
    "fast_window": 20,
    "slow_window": 50,
    "num_trades": 5,
    "win_rate_pct": 60.0,
    "total_return_pct": 4.2,
    "sharpe": 1.1,
}
UNPROFITABLE_BACKTEST = {**PROFITABLE_BACKTEST, "win_rate_pct": 20.0, "total_return_pct": -3.0}


def test_bullish_trend_and_profitable_backtest_goes_long():
    box = FakeToolBox(BULLISH_PRICE, PROFITABLE_BACKTEST)
    thesis, trace = run_rule_based_agent("EURUSD", box)
    assert "LONG" in thesis
    assert len(box.orders) == 1
    assert box.orders[0]["side"] == "long"
    assert any(t.name == "place_paper_order" for t in trace)


def test_bearish_trend_and_profitable_backtest_goes_short():
    box = FakeToolBox(BEARISH_PRICE, PROFITABLE_BACKTEST)
    thesis, _trace = run_rule_based_agent("EURUSD", box)
    assert "SHORT" in thesis
    assert box.orders[0]["side"] == "short"


def test_bullish_trend_but_unprofitable_backtest_stays_flat():
    box = FakeToolBox(BULLISH_PRICE, UNPROFITABLE_BACKTEST)
    thesis, _trace = run_rule_based_agent("EURUSD", box)
    assert "FLAT" in thesis
    assert box.orders == []


def test_missing_price_data_short_circuits_with_error_message():
    box = FakeToolBox({"error": "no data"}, PROFITABLE_BACKTEST)
    thesis, trace = run_rule_based_agent("EURUSD", box)
    assert "no data" in thesis
    assert len(trace) == 1
    assert box.orders == []


def test_unavailable_graph_context_is_rendered_as_text_not_a_dict():
    box = FakeToolBox(BULLISH_PRICE, PROFITABLE_BACKTEST, graph_context={"error": "Neo4j unavailable"})
    thesis, _trace = run_rule_based_agent("EURUSD", box)
    assert "Neo4j unavailable" in thesis
    assert "unmodelled macro" in thesis
