"""Small dependency-light vector store: cosine similarity over an in-memory
matrix, persisted to a single pickle file. Not meant to scale past a few
thousand documents — swap for Chroma/pgvector/etc. for a production corpus.
"""
from __future__ import annotations

import pickle
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from agentic_forex.rag.embeddings import Embedder


@dataclass
class Document:
    id: str
    text: str
    metadata: dict


@dataclass
class ScoredDocument:
    document: Document
    score: float


class VectorStore:
    def __init__(self, embedder: Embedder):
        self.embedder = embedder
        self.documents: list[Document] = []
        self._vectors: np.ndarray | None = None

    def build(self, documents: list[Document]) -> None:
        self.documents = documents
        texts = [d.text for d in documents]
        self.embedder.fit(texts)
        self._vectors = self.embedder.embed(texts)

    def search(self, query: str, top_k: int = 3) -> list[ScoredDocument]:
        if self._vectors is None or not self.documents:
            return []
        query_vec = self.embedder.embed([query])[0]
        scores = _cosine_similarities(self._vectors, query_vec)
        ranked = sorted(zip(self.documents, scores), key=lambda pair: pair[1], reverse=True)
        return [ScoredDocument(doc, float(score)) for doc, score in ranked[:top_k] if score > 0]

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("wb") as f:
            pickle.dump(
                {"embedder": self.embedder, "documents": self.documents, "vectors": self._vectors}, f
            )

    @classmethod
    def load(cls, path: Path) -> "VectorStore":
        with path.open("rb") as f:
            data = pickle.load(f)
        store = cls(data["embedder"])
        store.documents = data["documents"]
        store._vectors = data["vectors"]
        return store


def _cosine_similarities(matrix: np.ndarray, vector: np.ndarray) -> np.ndarray:
    denom = np.linalg.norm(matrix, axis=1) * np.linalg.norm(vector)
    denom[denom == 0] = 1e-9
    return (matrix @ vector) / denom
