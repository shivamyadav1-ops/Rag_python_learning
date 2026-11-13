"""
Word document (.docx, .doc) ingestion module.

Supports:
1. Native python-docx parsing (if installed)
2. Zero-dependency XML parsing fallback using zipfile and ElementTree
"""

import logging
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path
from typing import List, Union

from langchain_core.documents import Document

from src.ingest.utils import clean_text

logger = logging.getLogger(__name__)


def load_docx(path: Union[str, Path]) -> List[Document]:
    """
    Extract text and tables from Word (.docx) documents.

    Implements a zero-dependency XML extraction fallback that parses
    the underlying 'word/document.xml' archive inside the .docx package,
    extracting all paragraphs and table contents.

    Args:
        path: Filepath to the Word document (.docx).

    Returns:
        List containing a Document object with extracted text and metadata.
    """
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"DOCX file not found: {path}")

    # Method 1: Try using python-docx if installed in the environment
    try:
        import docx  # type: ignore

        doc = docx.Document(str(path))
        full_text: List[str] = []

        # Extract paragraphs
        for para in doc.paragraphs:
            if para.text.strip():
                full_text.append(para.text.strip())

        # Extract table cells
        for table in doc.tables:
            for row in table.rows:
                row_text = " | ".join(cell.text.strip() for cell in row.cells if cell.text.strip())
                if row_text:
                    full_text.append(row_text)

        content = "\n\n".join(full_text)

    except ImportError:
        # Method 2: Zero-dependency fallback using zipfile & XML parsing
        try:
            with zipfile.ZipFile(path) as docx_zip:
                xml_content = docx_zip.read("word/document.xml")
                tree = ET.fromstring(xml_content)
                namespaces = {"w": "http://schemas.openxmlformats.org/wordprocessingml/2006/main"}

                paragraphs = []
                for p in tree.iterfind(".//w:p", namespaces):
                    texts = [
                        node.text
                        for node in p.iterfind(".//w:t", namespaces)
                        if node.text
                    ]
                    if texts:
                        paragraphs.append("".join(texts))

                content = "\n\n".join(paragraphs)
        except Exception as exc:
            logger.warning(f"Could not parse docx {path.name}: {exc}")
            content = ""

    cleaned = clean_text(content)
    if not cleaned:
        return []

    metadata = {
        "source": path.name,
        "file_path": str(path.resolve()),
        "doc_type": "docx",
        "content_type": "text",
    }
    return [Document(page_content=cleaned, metadata=metadata)]
