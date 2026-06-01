import logging
import numpy as np

from src.ingestion.embedder import (
    load_indexes,
    get_embedding,
)
from src.config import TOP_K_RETRIEVAL

logger = logging.getLogger(__name__)

# module-level cached indexes/metadata
_doc_index = None
_chunk_index = None
_docs_meta = None
_chunks_meta = None


def _ensure_index():
    """
    Lazy-load document index + chunk index + chunk metadata.
    """
    global _doc_index, _chunk_index, _docs_meta, _chunks_meta
    if _doc_index is None or _chunk_index is None or _chunks_meta is None:
        try:
            _doc_index, _chunk_index, _docs_meta, _chunks_meta = load_indexes()
            logger.info("Loaded doc index and chunk index; %d chunks available", len(_chunks_meta))
        except Exception as e:
            logger.exception("Failed to load indexes/metadata")
            raise RuntimeError("Failed to load retrieval indexes/metadata") from e


def _cosine(a: np.ndarray, b: np.ndarray) -> float:
    na = a / (np.linalg.norm(a) + 1e-10)
    nb = b / (np.linalg.norm(b) + 1e-10)
    return float(np.dot(na, nb))


def retrieve(query, k=5):
    """
    Two-stage retrieve:
      1) search document-level FAISS index for top documents
      2) use chunk-level FAISS index to get fine-grained candidates and filter by doc_ids,
         then return top-k chunks
    """
    _ensure_index()

    q_emb = get_embedding(query).astype(np.float32)
    q_emb_norm = q_emb / (np.linalg.norm(q_emb) + 1e-10)

    # FAISS expects shape (1, dim)
    q_vec = np.expand_dims(q_emb_norm, axis=0)

    # search document index for coarse candidates
    distances, indices = _doc_index.search(q_vec, min(len(_docs_meta), TOP_K_RETRIEVAL))
    doc_ids = {int(i) for i in indices[0] if int(i) >= 0}

    logger.debug("Top doc ids: %s", doc_ids)

    # search chunk index for a larger candidate set, then filter by doc_ids
    # pick a multiplier to ensure enough candidates; cap at total chunks
    multiplier = 10
    search_k = min(len(_chunks_meta), max(k * multiplier, k))
    dists_chunks, idxs_chunks = _chunk_index.search(q_vec, search_k)

    scored = []
    seen = set()
    for dist_row, idx_row in zip(dists_chunks, idxs_chunks):
        for dist, idx in zip(dist_row, idx_row):
            if int(idx) < 0 or int(idx) >= len(_chunks_meta):
                continue
            if idx in seen:
                continue
            cmeta = _chunks_meta[int(idx)]
            if cmeta.get("doc_id") not in doc_ids:
                continue
            # use dist as score (IndexFlatIP with normalized vectors => cosine)
            score = float(dist)
            scored.append((score, int(idx), cmeta))
            seen.add(int(idx))
            if len(scored) >= k:
                break
        if len(scored) >= k:
            break

    # fallback: if not enough scored from chunk index restricted to doc_ids,
    # score remaining candidate_chunks in-memory (safe fallback)
    if len(scored) < k:
        candidate_chunks = [c for c in _chunks_meta if (c.get("doc_id") in doc_ids)]
        for c in candidate_chunks:
            emb = c.get("embedding")
            if emb is None:
                continue
            score = _cosine(q_emb, emb)
            scored.append((score, c["chunk_id"], c))
        scored.sort(key=lambda x: x[0], reverse=True)

    # return top-k by score
    scored.sort(key=lambda x: x[0], reverse=True)
    results = []
    for score, idx, c in scored[:k]:
        item = dict(c)
        item["score"] = float(score)
        # remove embedding heavy object from caller view
        item.pop("embedding", None)
        results.append(item)

    return results


if __name__ == "__main__":

    results = retrieve(
        "How do transformers use attention?"
    )

    for result in results:

        print("\n----------------")
        print(result["source"])
        print(f"page {result['page']}")
        print(
            f"distance {result['distance']}"
        )
        print(
            result["text"][:300]
        )