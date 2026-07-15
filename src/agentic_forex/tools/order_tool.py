"""Tool: place a simulated paper order once the agent has a thesis."""
from __future__ import annotations

from agentic_forex.paper_trading.ledger import PaperLedger


def place_paper_order(ledger: PaperLedger, pair: str, side: str, size: float, rationale: str) -> dict:
    order = ledger.place_order(pair=pair, side=side, size=size, rationale=rationale)
    return order.as_dict()
