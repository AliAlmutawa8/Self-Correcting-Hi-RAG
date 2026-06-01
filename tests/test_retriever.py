import numpy as np

from src.retrieval import retriever


class _FakeIndex:
    def search(self, qvec, k):
        # return one distance and one index
        return np.array([[0.123]]), np.array([[0]])


def test_retrieve_returns_results(monkeypatch):
    fake_chunks = [{"source": "a.pdf", "page": 1, "text": "hello"}]
    # monkeypatch module-level load_index and get_embedding
    monkeypatch.setattr(retriever, "load_index", lambda: (_FakeIndex(), fake_chunks))
    monkeypatch.setattr(retriever, "get_embedding", lambda q: np.array([0.1, 0.2], dtype=np.float32))

    results = retriever.retrieve("query", k=1)
    assert isinstance(results, list)
    assert results[0]["source"] == "a.pdf"
    assert "distance" in results[0]