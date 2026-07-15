#!/usr/bin/env python3
"""Build the forex knowledge graph in Neo4j from seed domain data.

Requires Neo4j running (see docker-compose.yml / `make neo4j-up`).
"""
from __future__ import annotations

import sys

from agentic_forex.knowledge_graph.loader import build_graph
from agentic_forex.knowledge_graph.neo4j_client import Neo4jClient


def main() -> None:
    client = Neo4jClient()
    if not client.verify_connectivity():
        print(
            "Could not connect to Neo4j. Start it with `make neo4j-up` "
            "(or `docker compose up -d neo4j`) and check .env settings.",
            file=sys.stderr,
        )
        sys.exit(1)

    build_graph(client, reset=True)
    print("Knowledge graph built from seed data.")
    client.close()


if __name__ == "__main__":
    main()
