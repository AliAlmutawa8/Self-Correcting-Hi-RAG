import json
import logging
from pathlib import Path

import faiss
import numpy as np
import ollama

from src.config import (
    VECTOR_DIR,
    INDEX_PATH,
    METADATA_PATH,
    DOC_INDEX_PATH,
    DOC_METADATA_PATH,
    EMBEDDING_MODEL as MODEL,
)

from src.ingestion.chunker import chunk_documents, chunk_text

logger = logging.getLogger(__name__)
Path(VECTOR_DIR).mkdir(parents=True, exist_ok=True)


def _normalize(v: np.ndarray) -> np.ndarray:
    v = np.array(v, dtype=np.float32)
    norm = np.linalg.norm(v) + 1e-10
    return v / norm


def _average_embeddings(list_of_embs):
    """Stack and average a list of 1D numpy embeddings (returns float32 1D array)."""
    embs = [np.array(e, dtype=np.float32) for e in list_of_embs if e is not None]
    if not embs:
        return None
    return np.mean(np.stack(embs, axis=0), axis=0).astype(np.float32)


def get_embedding(text: str, part_size: int = 3000, overlap: int = 200) -> np.ndarray:
    """
    Return a single float32 numpy embedding for `text`.

    If the text is too long for the embedding endpoint, split it into
    overlapping parts (using chunk_text) and average the part embeddings.
    """
    if not text:
        raise ValueError("get_embedding called with empty text")

    # try a single call first
    try:
        response = ollama.embed(model=MODEL, input=text)
        emb = response["embeddings"][0]
        return np.array(emb, dtype=np.float32)
    except Exception as e:
        msg = str(e).lower()
        # fall back to splitting when the model complains about context length
        if "context" in msg or "length" in msg or "exceed" in msg:
            logger.warning("Embedding input too long, splitting into parts and averaging embeddings")
            parts = chunk_text(text, chunk_size=part_size, overlap=overlap)
            if not parts:
                raise RuntimeError("Failed to split text for embedding fallback") from e

            part_embs = []
            for i, p in enumerate(parts):
                try:
                    r = ollama.embed(model=MODEL, input=p)
                    part_embs.append(r["embeddings"][0])
                except Exception as e2:
                    logger.warning("Failed to embed part %d (%d chars): %s", i, len(p), e2)
                    # continue to attempt remaining parts
                    continue

            avg = _average_embeddings(part_embs)
            if avg is None:
                raise RuntimeError("All part embeddings failed") from e
            return avg
        # re-raise for other errors
        raise


def build_and_save(documents):
    """
    Build document-level FAISS index and chunk metadata+embeddings,
    and a chunk-level FAISS index.

    documents: list of page dicts {"source","page","text"}.
    Produces:
      - DOC_INDEX_PATH (FAISS index for per-document vectors)
      - DOC_METADATA_PATH (json with doc_id, source)
      - INDEX_PATH (FAISS index for chunk vectors)
      - METADATA_PATH (json with chunk-level metadata including chunk embeddings)
    """
    # group pages into documents by source
    docs_by_source = {}
    for page in documents:
        src = page.get("source", "unknown")
        docs_by_source.setdefault(src, []).append(page)

    docs_meta = []
    doc_embeddings = []

    # create doc-level text by concatenating pages (simple heuristic)
    for doc_id, (src, pages) in enumerate(docs_by_source.items()):
        pages_sorted = sorted(pages, key=lambda p: p.get("page", 0))
        full_text = "\n\n".join(p["text"] for p in pages_sorted if p.get("text"))
        emb = get_embedding(full_text)
        emb = _normalize(emb)
        docs_meta.append({"doc_id": doc_id, "source": src})
        doc_embeddings.append(emb)

    if not doc_embeddings:
        raise RuntimeError("No documents to embed")

    # build document FAISS index (normalized inner-product = cosine)
    doc_matrix = np.vstack(doc_embeddings).astype(np.float32)
    dim = doc_matrix.shape[1]
    faiss.normalize_L2(doc_matrix)
    doc_index = faiss.IndexFlatIP(dim)
    doc_index.add(doc_matrix)
    faiss.write_index(doc_index, DOC_INDEX_PATH)
    logger.info("Wrote document FAISS index to %s", DOC_INDEX_PATH)

    # chunk pages into chunks and embed each chunk
    chunked = chunk_documents(documents)
    chunk_meta = []
    chunk_embeddings = []

    # map source -> doc_id for chunk bookkeeping
    source_to_doc = {d["source"]: d["doc_id"] for d in docs_meta}

    for c in chunked:
        source = c.get("source", "unknown")
        doc_id = source_to_doc.get(source, None)
        text = c.get("text", "")
        emb = get_embedding(text)
        emb = _normalize(emb)
        chunk_meta.append(
            {
                "chunk_id": c["chunk_id"],
                "doc_id": doc_id,
                "source": source,
                "page": c.get("page", -1),
                "text": text,
                "embedding": emb.tolist(),
            }
        )
        chunk_embeddings.append(emb)

    if not chunk_embeddings:
        raise RuntimeError("No chunks to embed")

    # save chunk metadata (embeddings as lists)
    with open(METADATA_PATH, "w", encoding="utf-8") as fh:
        json.dump(chunk_meta, fh, ensure_ascii=False, indent=2)
    logger.info("Wrote chunk metadata to %s", METADATA_PATH)

    # build chunk FAISS index and persist it
    chunk_matrix = np.vstack(chunk_embeddings).astype(np.float32)
    faiss.normalize_L2(chunk_matrix)
    dim_c = chunk_matrix.shape[1]
    chunk_index = faiss.IndexFlatIP(dim_c)
    chunk_index.add(chunk_matrix)
    faiss.write_index(chunk_index, INDEX_PATH)
    logger.info("Wrote chunk FAISS index to %s", INDEX_PATH)

    # save doc metadata (without storing full embeddings to JSON to keep file small)
    with open(DOC_METADATA_PATH, "w", encoding="utf-8") as fh:
        json.dump([{"doc_id": d["doc_id"], "source": d["source"]} for d in docs_meta], fh, ensure_ascii=False, indent=2)
    logger.info("Wrote doc metadata to %s", DOC_METADATA_PATH)

    return True


def load_indexes():
    """
    Load document FAISS index, chunk FAISS index and chunk metadata (with chunk embeddings).
    Returns: (doc_index, chunk_index, docs_meta, chunks_meta)
    """
    if not Path(DOC_INDEX_PATH).exists():
        raise FileNotFoundError(f"Document index not found: {DOC_INDEX_PATH}")
    if not Path(INDEX_PATH).exists():
        raise FileNotFoundError(f"Chunk index not found: {INDEX_PATH}")
    if not Path(METADATA_PATH).exists():
        raise FileNotFoundError(f"Chunk metadata not found: {METADATA_PATH}")
    if not Path(DOC_METADATA_PATH).exists():
        raise FileNotFoundError(f"Doc metadata not found: {DOC_METADATA_PATH}")

    doc_index = faiss.read_index(DOC_INDEX_PATH)
    chunk_index = faiss.read_index(INDEX_PATH)

    with open(DOC_METADATA_PATH, "r", encoding="utf-8") as fh:
        docs_meta = json.load(fh)

    with open(METADATA_PATH, "r", encoding="utf-8") as fh:
        chunks_meta = json.load(fh)

    # convert chunk embeddings back to numpy arrays for fast scoring
    for c in chunks_meta:
        c["embedding"] = np.array(c["embedding"], dtype=np.float32)

    return doc_index, chunk_index, docs_meta, chunks_meta


if __name__ == "__main__":
    """
    CLI helper: build indexes and metadata from PDFs in DATA_DIR (or --data-dir).
    Writes doc_index, chunk_index and metadata files to VECTOR_DIR as configured.
    """
    import argparse
    import sys
    from src.logging_config import setup_logging
    from src.ingestion.loader import load_documents
    from src.config import DATA_DIR

    setup_logging()

    p = argparse.ArgumentParser(prog="embedder", description="Build FAISS indexes and chunk metadata from PDFs")
    p.add_argument("--data-dir", "-d", default=DATA_DIR, help="Directory containing PDFs (defaults to config.DATA_DIR)")
    args = p.parse_args()

    try:
        logger.info("Starting embedder; loading documents from %s", args.data_dir)
        documents = load_documents(data_dir=args.data_dir)
        if not documents:
            logger.error("No documents found in %s; aborting", args.data_dir)
            sys.exit(2)

        logger.info("Embedding %d pages (these will be chunked and indexed)...", len(documents))
        build_and_save(documents)
        logger.info("Embedding and index build complete. Files written to %s", VECTOR_DIR)
    except Exception as e:
        logger.exception("Embedder failed: %s", e)
        sys.exit(1)