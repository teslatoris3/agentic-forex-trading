"""Load the sample market-commentary corpus and build the RAG vector store."""
from __future__ import annotations

from pathlib import Path

from agentic_forex.config import NEWS_DIR, settings
from agentic_forex.rag.embeddings import TfidfEmbedder
from agentic_forex.rag.vector_store import Document, VectorStore


def load_news_documents(news_dir: Path | None = None) -> list[Document]:
    news_dir = news_dir or NEWS_DIR
    documents = []
    for path in sorted(news_dir.glob("*.txt")):
        text = path.read_text().strip()
        documents.append(Document(id=path.stem, text=text, metadata={"source": path.name}))
    if not documents:
        raise ValueError(f"No .txt documents found in {news_dir}")
    return documents


def build_vector_store(news_dir: Path | None = None) -> VectorStore:
    documents = load_news_documents(news_dir)
    store = VectorStore(TfidfEmbedder())
    store.build(documents)
    return store


def main() -> None:
    store = build_vector_store()
    store.save(settings.vector_store_path)
    print(f"Indexed {len(store.documents)} documents -> {settings.vector_store_path}")


if __name__ == "__main__":
    main()
