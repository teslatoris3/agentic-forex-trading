"""Tool: RAG lookup — retrieves relevant market commentary passages."""
from __future__ import annotations

from agentic_forex.rag.retriever import RagRetriever


def search_market_commentary(retriever: RagRetriever, query: str, top_k: int = 3) -> str:
    return retriever.search_as_context(query, top_k=top_k)
