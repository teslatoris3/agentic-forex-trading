"""High-level retriever the agent's `rag_search` tool calls into."""
from __future__ import annotations

from pathlib import Path

from agentic_forex.config import settings
from agentic_forex.rag.vector_store import ScoredDocument, VectorStore


class RagRetriever:
    def __init__(self, store: VectorStore):
        self.store = store

    @classmethod
    def from_path(cls, path: Path | None = None) -> "RagRetriever":
        store = VectorStore.load(path or settings.vector_store_path)
        return cls(store)

    def search(self, query: str, top_k: int = 3) -> list[ScoredDocument]:
        return self.store.search(query, top_k=top_k)

    def search_as_context(self, query: str, top_k: int = 3) -> str:
        results = self.search(query, top_k=top_k)
        if not results:
            return "No relevant market commentary found in the RAG store."
        lines = [f"Retrieved market commentary for query: {query!r}"]
        for r in results:
            source = r.document.metadata.get("source", r.document.id)
            lines.append(f"- [{source}, relevance {r.score:.2f}] {r.document.text.strip()}")
        return "\n".join(lines)
