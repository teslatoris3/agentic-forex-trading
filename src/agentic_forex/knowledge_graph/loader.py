"""Builds the forex domain knowledge graph in Neo4j from `schema.py` seed data."""
from __future__ import annotations

from agentic_forex.knowledge_graph import schema
from agentic_forex.knowledge_graph.neo4j_client import Neo4jClient

CONSTRAINTS = [
    "CREATE CONSTRAINT currency_code IF NOT EXISTS FOR (c:Currency) REQUIRE c.code IS UNIQUE",
    "CREATE CONSTRAINT pair_symbol IF NOT EXISTS FOR (p:CurrencyPair) REQUIRE p.symbol IS UNIQUE",
    "CREATE CONSTRAINT driver_name IF NOT EXISTS FOR (d:MacroDriver) REQUIRE d.name IS UNIQUE",
    "CREATE CONSTRAINT session_name IF NOT EXISTS FOR (s:TradingSession) REQUIRE s.name IS UNIQUE",
]


def build_graph(client: Neo4jClient, reset: bool = True) -> None:
    if reset:
        client.write("MATCH (n) DETACH DELETE n")

    for stmt in CONSTRAINTS:
        client.write(stmt)

    for code in schema.CURRENCIES:
        client.write("MERGE (c:Currency {code: $code})", code=code)

    for symbol, info in schema.CURRENCY_PAIRS.items():
        client.write("MERGE (p:CurrencyPair {symbol: $symbol})", symbol=symbol)
        client.write(
            """
            MATCH (p:CurrencyPair {symbol: $symbol}), (base:Currency {code: $base})
            MERGE (p)-[:HAS_BASE]->(base)
            """,
            symbol=symbol,
            base=info["base"],
        )
        client.write(
            """
            MATCH (p:CurrencyPair {symbol: $symbol}), (quote:Currency {code: $quote})
            MERGE (p)-[:HAS_QUOTE]->(quote)
            """,
            symbol=symbol,
            quote=info["quote"],
        )

    for name in schema.TRADING_SESSIONS:
        info = schema.TRADING_SESSIONS[name]
        client.write(
            "MERGE (s:TradingSession {name: $name}) SET s.open_utc = $open_utc, s.close_utc = $close_utc",
            name=name,
            open_utc=info["open_utc"],
            close_utc=info["close_utc"],
        )

    for symbol, sessions in schema.PAIR_ACTIVE_SESSIONS.items():
        for session_name in sessions:
            client.write(
                """
                MATCH (p:CurrencyPair {symbol: $symbol}), (s:TradingSession {name: $session_name})
                MERGE (p)-[:ACTIVE_DURING]->(s)
                """,
                symbol=symbol,
                session_name=session_name,
            )

    for name, description in schema.MACRO_DRIVERS.items():
        client.write(
            "MERGE (d:MacroDriver {name: $name}) SET d.description = $description",
            name=name,
            description=description,
        )

    for driver_name, currency_code, direction in schema.DRIVER_INFLUENCES:
        client.write(
            """
            MATCH (d:MacroDriver {name: $driver_name}), (c:Currency {code: $currency_code})
            MERGE (d)-[r:INFLUENCES]->(c)
            SET r.direction = $direction
            """,
            driver_name=driver_name,
            currency_code=currency_code,
            direction=direction,
        )

    for symbol, drivers in schema.PAIR_DRIVERS.items():
        for driver_name, weight in drivers:
            client.write(
                """
                MATCH (p:CurrencyPair {symbol: $symbol}), (d:MacroDriver {name: $driver_name})
                MERGE (p)-[r:DRIVEN_BY]->(d)
                SET r.weight = $weight
                """,
                symbol=symbol,
                driver_name=driver_name,
                weight=weight,
            )

    for pair_a, pair_b, coefficient in schema.PAIR_CORRELATIONS:
        client.write(
            """
            MATCH (a:CurrencyPair {symbol: $pair_a}), (b:CurrencyPair {symbol: $pair_b})
            MERGE (a)-[r:CORRELATES_WITH]->(b)
            SET r.coefficient = $coefficient
            MERGE (b)-[r2:CORRELATES_WITH]->(a)
            SET r2.coefficient = $coefficient
            """,
            pair_a=pair_a,
            pair_b=pair_b,
            coefficient=coefficient,
        )
