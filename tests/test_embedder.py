import numpy as np

from src.ingestion import embedder


def test_get_embedding_returns_numpy(monkeypatch):
    def _fake_embed(model, input):
        return {"embeddings": [[0.1, 0.2, 0.3]]}

    monkeypatch.setattr(embedder, "ollama", type("M", (), {"embed": _fake_embed}))
    arr = embedder.get_embedding("some text")
    assert isinstance(arr, np.ndarray)
    assert arr.dtype == np.float32
    assert arr.shape == (3,)