# Agentic Forex Trading

![Agent tool-calling loop](./portfolio/motion-agent-loop.gif)

| Architecture | Backtest (real data) | Trade thesis (real output) |
|---|---|---|
| ![Architecture](./portfolio/01-architecture.png) | ![Backtest equity](./portfolio/02-backtest-equity.png) | ![Trade thesis](./portfolio/03-trade-thesis.png) |

A forex market-analysis system built around a **tool-calling LLM agent** that
reasons over a **Neo4j knowledge graph** (KAG) and a **retrieval-augmented**
document store (RAG) to produce explainable trade theses — with a
deterministic backtest engine to check the agent's reasoning against
historical price action.

This is a research/portfolio project. It does not place real trades. Order
execution is a simulated, in-memory paper-trading ledger.

## Why this exists

Classical ML trading pipelines (see [`ML-Algotrading-Project`](https://github.com/teslatoris3/ML-Algotrading-Project))
turn OHLCV data into features and let a model output a numeric probability.
That's fast, but it can't tell you *why* — it can't reason about a rate
decision, a correlated pair breaking down, or a headline that just moved
the market.

This project explores the complementary approach: give an LLM agent
**structured tools** instead of raw context, and let it decide when to
pull price history, when to walk the knowledge graph for causal/relational
context, when to search market commentary, and when to run a backtest to
sanity-check its own thesis before committing to a view.

## Architecture

```
                         ┌─────────────────────────┐
                         │   Trade Agent (LLM)      │
                         │  Anthropic tool-use loop │
                         │  (rule-based fallback)   │
                         └────────────┬─────────────┘
                                      │ decides which tool to call, in a loop
              ┌───────────────┬───────┴────────┬────────────────┬─────────────┐
              ▼               ▼                ▼                ▼             ▼
      ┌───────────────┐ ┌───────────┐  ┌───────────────┐ ┌─────────────┐ ┌──────────┐
      │ market_data    │ │ graph_    │  │ rag_search     │ │ backtest    │ │ order    │
      │ (OHLCV/        │ │ query     │  │ (news/         │ │ (validate   │ │ (paper   │
      │ indicators)    │ │ (KAG)     │  │ commentary)    │ │ thesis)     │ │ ledger)  │
      └───────┬────────┘ └─────┬─────┘  └───────┬────────┘ └──────┬──────┘ └────┬─────┘
              │                │                │                 │             │
              ▼                ▼                ▼                 ▼             ▼
      ┌───────────────┐ ┌───────────────┐ ┌──────────────┐ ┌─────────────┐ ┌──────────┐
      │ sample OHLCV   │ │ Neo4j graph:  │ │ local vector │ │ vectorized  │ │ in-memory│
      │ CSVs           │ │ pairs, macro  │ │ store over   │ │ backtest    │ │ position/│
      │                │ │ drivers,      │ │ sample news/ │ │ engine      │ │ PnL      │
      │                │ │ sessions,     │ │ commentary   │ │             │ │ ledger   │
      │                │ │ correlations  │ │ docs (TF-IDF)│ │             │ │          │
      └───────────────┘ └───────────────┘ └──────────────┘ └─────────────┘ └──────────┘
```

**KAG (Knowledge-Augmented Generation):** `knowledge_graph/kag_retriever.py`
runs parameterized Cypher templates against Neo4j (currency-pair
correlations, macro drivers, session overlaps) and returns structured facts
the agent can cite verbatim — this is deliberately *not* free-text graph
dump, it's the same discipline as RAG chunking but for structured data.

**RAG:** `rag/` embeds a small corpus of market commentary / macro notes
with TF-IDF (swappable for `sentence-transformers`) into a local, dependency
-light cosine-similarity vector store, and retrieves the top-k passages
relevant to the agent's current question.

**Tool calling:** `agent/orchestrator.py` drives an Anthropic
`tool_use` loop — the model picks tools, receives structured results, and
iterates until it produces a final trade thesis with cited evidence. If no
`ANTHROPIC_API_KEY` is configured, `agent/rule_based.py` provides a
deterministic fallback that calls the same tools in a fixed order, so the
demo and test suite run with zero API cost.

## Project layout

```
src/agentic_forex/
  data/              sample OHLCV loader
  knowledge_graph/   Neo4j schema, client, graph loader, KAG retriever
  rag/               embeddings, vector store, document ingestion, retriever
  tools/             tool implementations + Anthropic tool-schema registry
  agent/             orchestrator (LLM loop) + rule-based fallback + prompts
  backtest/          vectorized backtest engine + metrics
  paper_trading/     simulated order ledger
scripts/             setup_graph.py, ingest_rag_docs.py, run_demo.py
data/sample/         synthetic OHLCV + sample market commentary docs
tests/               unit tests (no external services required)
```

## Quickstart

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# 1. Start Neo4j (optional for the KAG parts of the demo)
docker compose up -d neo4j

# 2. Build the knowledge graph and the RAG index from sample data
python scripts/setup_graph.py
python scripts/ingest_rag_docs.py

# 3. Run the agent end-to-end (works without ANTHROPIC_API_KEY, using the
#    rule-based fallback; set the key to use live Claude tool-calling)
python scripts/run_demo.py --pair EURUSD
```

Run the test suite (no Neo4j/API key required — graph and LLM calls are
faked/skipped in unit tests):

```bash
pytest
```

## Status / scope

This is a demonstration of the architecture (KAG + RAG + tool-calling
agent + backtest-grounded validation), built on synthetic sample data.
Swapping `data/sample` for a live feed (Dukascopy/MetaTrader, as in the
sister project) and pointing `rag/ingest_documents.py` at a real news feed
is the natural next step before any live use.

## License

MIT — see [LICENSE](LICENSE).
