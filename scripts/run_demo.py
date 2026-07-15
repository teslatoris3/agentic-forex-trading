#!/usr/bin/env python3
"""End-to-end demo: generate sample data if needed, then run the agent on a
pair and print its trade thesis. Works with or without Neo4j / an
ANTHROPIC_API_KEY (tools degrade gracefully; the agent falls back to a
deterministic rule-based loop).
"""
from __future__ import annotations

import argparse

from agentic_forex.agent.trade_agent import TradeAgent
from agentic_forex.data import generate_sample_ohlcv


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the agentic forex demo end-to-end.")
    parser.add_argument("--pair", default="EURUSD", help="Currency pair to analyze, e.g. EURUSD")
    args = parser.parse_args()

    generate_sample_ohlcv()

    agent = TradeAgent()
    result = agent.analyze(args.pair.upper())

    engine = "Claude tool-use agent" if result.used_llm else "rule-based fallback (no ANTHROPIC_API_KEY set)"
    print(f"--- analysis engine: {engine} ---\n")
    print(result.thesis)


if __name__ == "__main__":
    main()
