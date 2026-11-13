"""
Unified multi-document dispatcher and batch scanner.

Routes arbitrary files to format-specific loaders by file extension.
"""

import logging
from pathlib import Path
from typing import List, Optional, Union

from langchain_core.documents import Document

from src.ingest.docx import load_docx
from src.ingest.email import load_email
from src.ingest.image import load_image_ocr
from src.ingest.pdf import load_pdf
from src.ingest.text import load_txt

logger = logging.getLogger(__name__)


def load_document(path: Union[str, Path]) -> List[Document]:
    """
    Auto-detect file format by extension and route to the appropriate loader.

    Supported formats:
    - .pdf                  -> load_pdf (PyMuPDF, tables, embedded flowcharts)
    - .docx, .doc           -> load_docx (Word loader)
    - .png, .jpg, .jpeg,
      .webp, .tiff, .bmp    -> load_image_ocr (Flowchart & Image OCR)
    - .eml, .msg            -> load_email (Email loader)
    - .txt, .md             -> load_txt (Text & Transcript loader)
    """
    path = Path(path)
    suffix = path.suffix.lower()

    if suffix == ".pdf":
        return load_pdf(path)
    elif suffix in (".docx", ".doc"):
        return load_docx(path)
    elif suffix in (".png", ".jpg", ".jpeg", ".webp", ".tiff", ".bmp"):
        return load_image_ocr(path)
    elif suffix in (".eml", ".msg"):
        return load_email(path)
    elif suffix in (".txt", ".md", ".transcript"):
        return load_txt(path)
    else:
        logger.info(f"Skipping unsupported file extension '{suffix}': {path.name}")
        return []


def load_multi_documents(
    folder: Union[str, Path] = "data",
    recursive: bool = True,
    extensions: Optional[List[str]] = None,
) -> List[Document]:
    """
    Ingest all supported document types from a folder.

    Args:
        folder: Path to directory containing documents.
        recursive: If True, search subdirectories recursively.
        extensions: Optional whitelist of extensions to ingest (e.g. ['.pdf', '.eml']).

    Returns:
        List of all extracted LangChain Documents.
    """
    folder_path = Path(folder)
    if not folder_path.is_dir():
        logger.warning(f"Ingestion directory does not exist: {folder_path}")
        return []

    pattern = "**/*" if recursive else "*"
    all_docs: List[Document] = []

    # Iterate over files in sorted order for deterministic ingestion
    for file_path in sorted(folder_path.glob(pattern)):
        if not file_path.is_file():
            continue

        if extensions and file_path.suffix.lower() not in extensions:
            continue

        try:
            docs = load_document(file_path)
            all_docs.extend(docs)
        except Exception as err:
            logger.error(f"Failed to ingest file '{file_path.name}': {err}")

    return all_docs
