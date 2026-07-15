"""Pluggable text embedding backends.

Default is TF-IDF (scikit-learn) — no model download, no API cost, good
enough to retrieve relevant market commentary from a small corpus. Swap in
`SentenceTransformerEmbedder` for dense semantic embeddings if the
`sentence-transformers` extra is installed.
"""
from __future__ import annotations

from typing import Protocol

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer


class Embedder(Protocol):
    def fit(self, texts: list[str]) -> None: ...
    def embed(self, texts: list[str]) -> np.ndarray: ...


class TfidfEmbedder:
    """Default embedder: TF-IDF over the corpus vocabulary."""

    def __init__(self, max_features: int = 4096):
        self._vectorizer = TfidfVectorizer(stop_words="english", max_features=max_features)
        self._fitted = False

    def fit(self, texts: list[str]) -> None:
        self._vectorizer.fit(texts)
        self._fitted = True

    def embed(self, texts: list[str]) -> np.ndarray:
        if not self._fitted:
            raise RuntimeError("TfidfEmbedder must be fit() on a corpus before embed()")
        return self._vectorizer.transform(texts).toarray()


class SentenceTransformerEmbedder:
    """Optional dense embedding backend (requires `sentence-transformers`)."""

    def __init__(self, model_name: str = "all-MiniLM-L6-v2"):
        from sentence_transformers import SentenceTransformer  # optional dependency

        self._model = SentenceTransformer(model_name)

    def fit(self, texts: list[str]) -> None:
        pass  # pretrained model, nothing to fit

    def embed(self, texts: list[str]) -> np.ndarray:
        return np.asarray(self._model.encode(texts))
