"""Knowledge-Augmented Generation: parameterized Cypher templates that turn
the graph into structured, citable facts for the agent — as opposed to
dumping raw graph text at the model.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from agentic_forex.knowledge_graph.neo4j_client import Neo4jClient


@dataclass
class PairContext:
    symbol: str
    base_currency: str
    quote_currency: str
    active_sessions: list[str] = field(default_factory=list)
    macro_drivers: list[dict] = field(default_factory=list)  # {name, description, weight, direction}
    correlated_pairs: list[dict] = field(default_factory=list)  # {symbol, coefficient}

    def as_context_block(self) -> str:
        lines = [f"Knowledge graph facts for {self.symbol} ({self.base_currency}/{self.quote_currency}):"]
        if self.active_sessions:
            lines.append(f"- Most actively traded during: {', '.join(self.active_sessions)}")
        for d in self.macro_drivers:
            arrow = "strengthens" if d["direction"] > 0 else "weakens"
            lines.append(
                f"- Macro driver '{d['name']}' (weight {d['weight']:.1f}): {d['description']} "
                f"An increase in this driver {arrow} its currency."
            )
        for c in self.correlated_pairs:
            direction = "positively" if c["coefficient"] > 0 else "negatively"
            lines.append(
                f"- Historically correlated {direction} with {c['symbol']} (coefficient {c['coefficient']:+.2f})"
            )
        return "\n".join(lines)


class KagRetriever:
    """Runs structured Cypher templates against the forex knowledge graph."""

    def __init__(self, client: Neo4jClient):
        self.client = client

    def pair_context(self, symbol: str) -> PairContext:
        base_row = self.client.run(
            """
            MATCH (p:CurrencyPair {symbol: $symbol})-[:HAS_BASE]->(base:Currency),
                  (p)-[:HAS_QUOTE]->(quote:Currency)
            RETURN base.code AS base, quote.code AS quote
            """,
            symbol=symbol,
        )
        if not base_row:
            raise ValueError(f"Unknown currency pair in graph: {symbol!r}")

        sessions = self.client.run(
            """
            MATCH (p:CurrencyPair {symbol: $symbol})-[:ACTIVE_DURING]->(s:TradingSession)
            RETURN s.name AS name ORDER BY s.name
            """,
            symbol=symbol,
        )

        drivers = self.client.run(
            """
            MATCH (p:CurrencyPair {symbol: $symbol})-[r:DRIVEN_BY]->(d:MacroDriver)
            OPTIONAL MATCH (p)-[:HAS_BASE|HAS_QUOTE]->(:Currency)<-[influence:INFLUENCES]-(d)
            RETURN DISTINCT d.name AS name, d.description AS description, r.weight AS weight,
                   coalesce(influence.direction, 1) AS direction
            ORDER BY r.weight DESC
            """,
            symbol=symbol,
        )

        correlations = self.client.run(
            """
            MATCH (p:CurrencyPair {symbol: $symbol})-[r:CORRELATES_WITH]->(other:CurrencyPair)
            RETURN other.symbol AS symbol, r.coefficient AS coefficient
            ORDER BY abs(r.coefficient) DESC
            """,
            symbol=symbol,
        )

        return PairContext(
            symbol=symbol,
            base_currency=base_row[0]["base"],
            quote_currency=base_row[0]["quote"],
            active_sessions=[s["name"] for s in sessions],
            macro_drivers=drivers,
            correlated_pairs=correlations,
        )
