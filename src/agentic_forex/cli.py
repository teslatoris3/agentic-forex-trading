"""CLI entry point: `python -m agentic_forex.cli analyze EURUSD`."""
from __future__ import annotations

import argparse

from agentic_forex.agent.trade_agent import TradeAgent


def main() -> None:
    parser = argparse.ArgumentParser(prog="agentic-forex", description="Agentic forex market analysis.")
    subparsers = parser.add_subparsers(dest="command", required=True)

    analyze_parser = subparsers.add_parser("analyze", help="Analyze a currency pair and print a trade thesis.")
    analyze_parser.add_argument("pair", help="Currency pair symbol, e.g. EURUSD")

    args = parser.parse_args()

    if args.command == "analyze":
        agent = TradeAgent()
        result = agent.analyze(args.pair.upper())
        engine = "Claude tool-use agent" if result.used_llm else "rule-based fallback (no ANTHROPIC_API_KEY set)"
        print(f"--- analysis engine: {engine} ---\n")
        print(result.thesis)


if __name__ == "__main__":
    main()
