from pathlib import Path
from pypdf import PdfReader
import logging
from src.config import DATA_DIR

logger = logging.getLogger(__name__)


def load_pdf(pdf_path):
    """
    Read a PDF file and return a list of page dicts.

    Each page dict: {"source": filename, "page": page_number, "text": page_text}.
    Pages that fail to extract or are empty are skipped. This is a best-effort reader.
    """
    reader = PdfReader(str(pdf_path))

    documents = []

    for page_num, page in enumerate(reader.pages, start=1):

        try:
            text = page.extract_text()
        except Exception as e:
            logger.warning("Error reading %s page %s: %s", pdf_path.name, page_num, e)
            continue

        if not text:
            continue

        text = text.strip()

        if len(text) == 0:
            continue

        documents.append(
            {
                "source": pdf_path.name,
                "page": page_num,
                "text": text
            }
        )

    return documents


def load_documents(data_dir=None):
    """
    Load all PDFs from data_dir (defaults to configured DATA_DIR).

    Returns a flat list of page-level document dicts. Raises FileNotFoundError
    when the data directory does not exist.
    """
    # use config.DATA_DIR when no explicit path supplied
    if data_dir is None:
        data_dir = DATA_DIR

    data_path = Path(data_dir)

    if not data_path.exists():
        raise FileNotFoundError(f"Directory does not exist: {data_dir}")

    all_documents = []
    pdf_files = list(data_path.rglob("*.[pP][dD][fF]"))
    logger.info("Found %d pdf(s) under %s: %s", len(pdf_files), data_path, [p.name for p in pdf_files])

    if not pdf_files:
        logger.info("No PDF files found in %s", data_dir)

    for pdf_file in pdf_files:
        logger.info("Loading %s (size=%d)", pdf_file, pdf_file.stat().st_size)
        docs = load_pdf(pdf_file)

        try:
            rel_source = pdf_file.relative_to(data_path).as_posix()
        except Exception:
            rel_source = str(pdf_file.resolve())

        for d in docs:
            d["source"] = rel_source

        if not docs:
            logger.warning("%s: no pages extracted (may be scanned images or unreadable)", pdf_file)
        else:
            logger.info(" -> extracted %d pages from %s", len(docs), pdf_file)

        all_documents.extend(docs)

    logger.info("Loaded %d pages from %d PDFs.", len(all_documents), len(pdf_files))

    return all_documents


if __name__ == "__main__":
    docs = load_documents()
    print("\nExample document:\n")
    if docs:
        print(docs[0])