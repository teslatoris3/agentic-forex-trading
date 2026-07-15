"""Tool: KAG lookup — structured facts from the Neo4j knowledge graph."""
from __future__ import annotations

from agentic_forex.knowledge_graph.kag_retriever import KagRetriever


def query_knowledge_graph(retriever: KagRetriever, pair: str) -> str:
    return retriever.pair_context(pair).as_context_block()
