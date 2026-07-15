"""In-memory simulated order ledger. No real execution — this is the
"place a trade" tool the agent uses to commit to a thesis in the demo."""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone

VALID_SIDES = {"long", "short"}


@dataclass
class Order:
    id: int
    pair: str
    side: str
    size: float
    rationale: str
    timestamp: str

    def as_dict(self) -> dict:
        return {
            "id": self.id,
            "pair": self.pair,
            "side": self.side,
            "size": self.size,
            "rationale": self.rationale,
            "timestamp": self.timestamp,
        }


@dataclass
class PaperLedger:
    orders: list[Order] = field(default_factory=list)

    def place_order(self, pair: str, side: str, size: float, rationale: str) -> Order:
        side = side.lower()
        if side not in VALID_SIDES:
            raise ValueError(f"side must be one of {VALID_SIDES}, got {side!r}")
        if size <= 0:
            raise ValueError("size must be positive")
        order = Order(
            id=len(self.orders) + 1,
            pair=pair,
            side=side,
            size=size,
            rationale=rationale,
            timestamp=datetime.now(timezone.utc).isoformat(),
        )
        self.orders.append(order)
        return order

    def open_positions(self) -> list[Order]:
        return list(self.orders)
