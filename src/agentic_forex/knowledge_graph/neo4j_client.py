"""Thin wrapper around the Neo4j driver with a context-managed session helper."""
from __future__ import annotations

from typing import Any

from neo4j import GraphDatabase

from agentic_forex.config import settings


class Neo4jClient:
    def __init__(self, uri: str | None = None, user: str | None = None, password: str | None = None):
        self._driver = GraphDatabase.driver(
            uri or settings.neo4j_uri,
            auth=(user or settings.neo4j_user, password or settings.neo4j_password),
        )

    def close(self) -> None:
        self._driver.close()

    def __enter__(self) -> "Neo4jClient":
        return self

    def __exit__(self, *exc_info: Any) -> None:
        self.close()

    def run(self, query: str, **params: Any) -> list[dict]:
        with self._driver.session() as session:
            result = session.run(query, **params)
            return [record.data() for record in result]

    def write(self, query: str, **params: Any) -> None:
        with self._driver.session() as session:
            session.execute_write(lambda tx: tx.run(query, **params).consume())

    def verify_connectivity(self) -> bool:
        try:
            self._driver.verify_connectivity()
            return True
        except Exception:
            return False
