# Agentic Forex Trading — Portfolio Assets

Motion graphic and screenshots generated from this repo's real code paths — not mockups. All figures come from actual runs against the sample OHLCV data checked into `data/sample/`.

## Motion graphic

![Agent tool-calling loop](./motion-agent-loop.gif)

MP4 version: [`motion-agent-loop.mp4`](./motion-agent-loop.mp4)

Visualizes the orchestration loop in `agent/orchestrator.py` — the agent calling `market_data` → `graph_query` → `rag_search` → `backtest` → `order`, then the resulting trade thesis typing out.

## Screens

| Architecture | Backtest (real data) | Trade thesis (real output) |
|---|---|---|
| ![Architecture](./01-architecture.png) | ![Backtest equity](./02-backtest-equity.png) | ![Trade thesis](./03-trade-thesis.png) |

- **Architecture** — the agent/tools/data-source pipeline described in the main [README](../README.md).
- **Backtest equity** — `run_sma_crossover_backtest("EURUSD")` run against `data/sample/eurusd_daily.csv`: 2 trades, 100% win rate, +4.18% return, Sharpe 3.36.
- **Trade thesis** — the literal stdout of `TradeAgent().analyze("EURUSD")` running the rule-based fallback (no `ANTHROPIC_API_KEY` needed, per the repo's zero-cost demo path).
