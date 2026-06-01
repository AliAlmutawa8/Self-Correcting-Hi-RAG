import logging
from src.config import CHUNK_SIZE, CHUNK_OVERLAP


logger = logging.getLogger(__name__)


def chunk_text(text, chunk_size=CHUNK_SIZE, overlap=CHUNK_OVERLAP):
    """
    Turn a long string into overlapping fixed-size pieces.

    - text: the input string to split.
    - chunk_size: max characters per chunk.
    - overlap: characters to repeat between consecutive chunks.

    Returns a list of chunk strings (in order). Empty or whitespace-only
    input returns an empty list. Raises ValueError when parameters are invalid.
    """
    logger.debug("chunk_text called: len(text)=%s chunk_size=%s overlap=%s", None if text is None else len(text), chunk_size, overlap)

    if not text:
        logger.debug("Input text empty or None -> returning []")
        return []

    text = text.strip()
    if not text:
        logger.debug("Input text whitespace-only after strip -> returning []")
        return []

    if chunk_size <= 0:
        logger.error("Invalid chunk_size: %s", chunk_size)
        raise ValueError("chunk_size must be > 0")

    step = chunk_size - overlap
    if step <= 0:
        logger.error("Invalid step: chunk_size=%s overlap=%s", chunk_size, overlap)
        raise ValueError("chunk_size must be larger than overlap")
    
    chunks = []
    start = 0
    text_len = len(text)

    while start < text_len:
        end = min(start + chunk_size, text_len)
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        start += step

    logger.debug("Produced %d chunks", len(chunks))
    return chunks


def chunk_documents(documents, chunk_size=CHUNK_SIZE, overlap=CHUNK_OVERLAP):
    """
    Convert page-level documents into a flat list of chunk dicts.

    Each returned dict contains: chunk_id, source, page, text.
    chunk_id is sequential across all documents.
    """
    chunked_documents = []
    chunk_id = 0

    for document in documents:
        src = document.get("source", "unknown")
        page = document.get("page", -1)
        text = document.get("text", "")

        for chunk in chunk_text(text, chunk_size=chunk_size, overlap=overlap):
            chunked_documents.append(
                {
                    "chunk_id": chunk_id,
                    "source": src,
                    "page": page,
                    "text": chunk
                }
            )
            chunk_id += 1

    logger.info("chunk_documents: converted %d documents into %d chunks", len(documents), len(chunked_documents))
    return chunked_documents


if __name__ == "__main__":
    import logging
    from src.ingestion.loader import load_documents

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")

    # load all PDFs from DATA_DIR and chunk them
    docs = load_documents()
    logger.info("Loaded %d pages from documents; starting chunking", len(docs))

    chunks = chunk_documents(docs)
    logger.info(
        "Produced %d chunks from %d pages across %d sources",
        len(chunks),
        len(docs),
        len(set(d["source"] for d in docs)),
    )

    if chunks:
        print("\nExample chunk:\n")
        print(chunks[0])