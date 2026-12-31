"""PDF and plain-text document parsing."""

import logging
from pathlib import Path

import pymupdf4llm

logger = logging.getLogger(__name__)


def parse_document(file_path: str) -> str:
    """Extract text from a PDF or read a plain-text file.

    Returns the document content as a single string.
    Raises FileNotFoundError or ValueError on bad input.
    """
    path = Path(file_path)

    if not path.exists():
        raise FileNotFoundError(f"Document not found: {file_path}")
    if not path.is_file():
        raise ValueError(f"Path is not a file: {file_path}")

    if path.suffix.lower() == ".pdf":
        text = pymupdf4llm.to_markdown(str(path))
        if not text or not text.strip():
            logger.warning("PDF produced empty text — may be a scanned image without OCR.")
        return text

    return path.read_text(encoding="utf-8")
