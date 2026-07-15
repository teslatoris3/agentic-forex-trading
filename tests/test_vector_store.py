from agentic_forex.rag.embeddings import TfidfEmbedder
from agentic_forex.rag.vector_store import Document, VectorStore


def _sample_store() -> VectorStore:
    docs = [
        Document("d1", "The Federal Reserve held interest rates steady amid sticky inflation.", {"source": "d1"}),
        Document("d2", "China manufacturing PMI data weighed on the Australian dollar.", {"source": "d2"}),
        Document("d3", "The Bank of Japan intervened to support the weakening yen.", {"source": "d3"}),
    ]
    store = VectorStore(TfidfEmbedder())
    store.build(docs)
    return store


def test_search_returns_most_relevant_document_first():
    store = _sample_store()
    results = store.search("Federal Reserve interest rate decision", top_k=2)
    assert results
    assert results[0].document.id == "d1"


def test_search_respects_top_k():
    store = _sample_store()
    results = store.search("central bank", top_k=1)
    assert len(results) <= 1


def test_search_on_empty_store_returns_empty_list():
    store = VectorStore(TfidfEmbedder())
    assert store.search("anything") == []


def test_save_and_load_round_trip(tmp_path):
    store = _sample_store()
    path = tmp_path / "index.pkl"
    store.save(path)

    loaded = VectorStore.load(path)
    results = loaded.search("yen intervention", top_k=1)
    assert results[0].document.id == "d3"
