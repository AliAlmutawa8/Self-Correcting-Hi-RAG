# Self-Correcting Hi-RAG

A small Hi-RAG (Hierarchical Retrieve-and-Generate) pipeline: ingest PDFs, chunk and embed text, index with FAISS, retrieve relevant chunks, generate answers with an LLM, and run a lightweight critic to self-evaluate and optionally retry queries.

---

## Key files
- `src/config.py` — central configuration (models, chunk sizes, paths).  
- `src/ingestion/loader.py` — PDF reader and dataset loader.  
- `src/ingestion/chunker.py` — deterministic chunking logic.  
- `src/ingestion/embedder.py` — embeddings and FAISS index save/load.  
- `src/retrieval/retriever.py` — lazy-loads index, performs retrieval.  
- `src/retrieval/reranker.py` — optional reranking of retrieved chunks.  
- `src/generation/generator.py` — builds prompts and calls the LLM.  
- `src/critique/critic.py` — evaluates answers and suggests retries.  
- `src/logging_config.py` — centralized logging setup.  
- `tests/` — unit tests (monkeypatch external deps).

---

## Features
- Config-driven defaults for models, thresholds, and paths.
- Synchronous, testable code paths (no asyncio required).
- Tests mock external dependencies (ollama, PdfReader, FAISS) so unit tests run offline.
- Clear separation: ingestion → embedding/index → retrieval → generation → critique.

---

## Prerequisites
- macOS or Linux
- Python 3.10+

---

## Installation (macOS)
1. Create and activate virtualenv:
```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
```

### Windows notes

Windows is supported but less tested. Recommended approaches:

- Preferred: use WSL2 (Ubuntu) or Docker and follow the macOS/Linux install steps inside that environment — this avoids FAISS wheel/build issues.
- Native Windows (alternate):
  - Create a conda environment and try: `conda create -n hi-rag -c conda-forge python=3.10 faiss-cpu`
  - Or use a venv and attempt `pip install faiss-cpu` (may fail; switch to conda/WSL if it does).
  - Activate venv:
    - PowerShell: `.\.venv\Scripts\Activate.ps1`
    - CMD: `.\.venv\Scripts\activate.bat`

If you hit FAISS install errors on Windows, try WSL2/Docker for a reproducible setup.

---

## Quick start — configure and run (recommended order)

1. Edit configuration
   - Open [`src/config.py`](src/config.py).
   - Set DATA_DIR to the folder that contains your PDFs (default: "docs/raw").
   - Set VECTOR_DIR if you want indexes written elsewhere.
   - Set model names (GENERATION_MODEL, EMBEDDING_MODEL, CRITIC_MODEL) to match your runtime (ollama model names or other client you use).
   - If you rely on a hosted LLM / embedding service, ensure any API keys or local servers (e.g., Ollama) are running and accessible.

2. Create and activate a virtual environment (macOS / Linux)
```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

3. Make the package importable (from project root)
```bash
export PYTHONPATH="$PWD/src"
```
(Alternatively install editable: `python -m pip install -e .`)

4. Verify loader finds documents
```bash
python - <<PY
from src.ingestion.loader import load_documents
docs = load_documents()
print("pages found:", len(docs))
print("unique sources:", len(set(d['source'] for d in docs)))
PY
```
If zero, ensure `src/config.py:DATA_DIR` points to the directory with PDFs and that PDFs contain extractable text.

5. Chunk all loaded documents
- Run the chunker module (it will load DATA_DIR and produce chunks in memory)
```bash
# option A: run as module (requires PYTHONPATH above)
python src/ingestion/chunker.py
# or run inline for quick check
python - <<PY
from src.ingestion.loader import load_documents
from src.ingestion.chunker import chunk_documents
docs = load_documents()
chunks = chunk_documents(docs)
print("chunks produced:", len(chunks))
PY
```

6. Build embeddings and FAISS indexes (embedder)
```bash
# runs build_and_save: chunks -> embeddings -> doc & chunk FAISS indexes + metadata
python src/ingestion/embedder.py
# or with explicit data dir
python src/ingestion/embedder.py --data-dir docs/raw
```
Output files are written to `VECTOR_DIR` (see [`src/config.py`](src/config.py)).

7. Run the interactive app
```bash
python app.py
```

## Notes / troubleshooting
- Logging: by default the project uses INFO level. For verbose debugging set `from src.logging_config import setup_logging; setup_logging(level=logging.DEBUG)` in your startup.
- If embeddings fail due to "context length", the embedder splits long texts into parts and averages part embeddings.
- Keep large binary artifacts (FAISS indexes, metadata) out of git — `.gitignore` now covers `docs/vector_store/