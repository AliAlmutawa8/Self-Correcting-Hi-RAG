# -----------------------
# MODEL CONFIG
# -----------------------

GENERATION_MODEL = "qwen3:latest"
EMBEDDING_MODEL = "nomic-embed-text"
RERANK_MODEL = "qwen3:latest"
CRITIC_MODEL = "qwen3:latest"


# -----------------------
# RETRIEVAL SETTINGS
# -----------------------

TOP_K_RETRIEVAL = 10
TOP_K_RERANK = 5
FINAL_CONTEXT_SIZE = 5

# -----------------------
# PATHS / STORAGE
# -----------------------
# base data dir for PDFs
DATA_DIR = "docs/raw"

# where to store vectors / indices
VECTOR_DIR = "docs/vector_store"

# chunk-level index/metadata (kept for compatibility)
INDEX_PATH = f"{VECTOR_DIR}/index.faiss"
METADATA_PATH = f"{VECTOR_DIR}/metadata.json"

# document-level (coarse) index/metadata
DOC_INDEX_PATH = f"{VECTOR_DIR}/doc_index.faiss"
DOC_METADATA_PATH = f"{VECTOR_DIR}/doc_metadata.json"

# -----------------------
# CHUNKING SETTINGS
# -----------------------

CHUNK_SIZE = 500
CHUNK_OVERLAP = 100


# -----------------------
# CONFIDENCE / HI-RAG LOGIC
# -----------------------
CONFIDENCE_THRESHOLD = 75
MAX_RETRIES = 2


# -----------------------
# EMBEDDING SETTINGS
# -----------------------

EMBEDDING_BATCH_SIZE = 32


# -----------------------
# RUNTIME BEHAVIOR
# -----------------------

VERBOSE = True
SHOW_SOURCES = True