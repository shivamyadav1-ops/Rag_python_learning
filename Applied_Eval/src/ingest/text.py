"""
Text transcripts and generic text (.txt, .md) ingestion module.

Supports:
1. Video/audio transcript cleaning and timestamp stripping
2. Plain text and markdown ingestion
3. Backward-compatible bulk transcript loader (load_transcripts)
"""

from pathlib import Path
from typing import List, Union

from langchain_core.documents import Document

from src.ingest.utils import clean_transcript


def load_txt(path: Union[str, Path]) -> List[Document]:
    """
    Load a plain text or markdown document (.txt, .md), applying transcript cleaning.

    Args:
        path: Filepath to the text file.

    Returns:
        List containing a Document object with cleaned text.
    """
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Text file not found: {path}")

    raw_text = path.read_text(encoding="utf-8", errors="replace")
    cleaned = clean_transcript(raw_text)

    metadata = {
        "source": path.name,
        "file_path": str(path.resolve()),
        "doc_type": "text",
        "content_type": "text",
    }
    return [Document(page_content=cleaned, metadata=metadata)]


def load_transcripts(folder: Union[str, Path] = "data/transcript") -> List[Document]:
    """
    Load all .txt files from the transcript folder.

    Maintained for complete backward compatibility with existing RAG retriever code.
    """
    docs: List[Document] = []
    folder_path = Path(folder)

    if not folder_path.is_dir():
        return docs

    for path in sorted(folder_path.glob("*.txt")):
        raw = path.read_text(encoding="utf-8", errors="replace")
        docs.append(
            Document(
                page_content=clean_transcript(raw),
                metadata={
                    "source": path.name,
                    "file_path": str(path.resolve()),
                    "doc_type": "transcript",
                    "content_type": "text",
                },
            )
        )

    return docs
