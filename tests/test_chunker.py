import logging
from src.ingestion.chunker import chunk_text, chunk_documents

logging.getLogger("src.ingestion.chunker").setLevel(logging.DEBUG)


def test_chunk_text_empty():
    assert chunk_text("") == []
    assert chunk_text("   ") == []
    assert chunk_text(None) == []


def test_chunk_text_basic():
    text = "a" * 1200
    chunks = chunk_text(text, chunk_size=500, overlap=100)
    # length calculation: step = 400 -> expected ceil((1200 - 500) / 400) + 1 = 3
    assert isinstance(chunks, list)
    assert len(chunks) >= 2
    # ensure concatenation covers start and end content
    assert chunks[0].startswith("a")
    assert chunks[-1].endswith("a")
    # no chunk should exceed chunk_size
    assert all(len(c) <= 500 for c in chunks)


def test_chunk_documents_assigns_ids():
    docs = [
        {"source": "file1.pdf", "page": 1, "text": " ".join(["x"] * 600)},
        {"source": "file2.pdf", "page": 2, "text": " ".join(["y"] * 300)},
    ]
    chunks = chunk_documents(docs, chunk_size=200, overlap=50)
    assert all("chunk_id" in c and "source" in c and "text" in c for c in chunks)
    # chunk_ids should be unique and sequential starting at 0
    ids = [c["chunk_id"] for c in chunks]
    assert ids == list(range(len(ids)))
    # sources preserved
    sources = set(c["source"] for c in chunks)
    assert sources == {"file1.pdf", "file2.pdf"}