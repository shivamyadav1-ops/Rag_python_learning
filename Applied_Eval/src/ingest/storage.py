"""
Chunk storage and JSON serialization module.

Provides utilities to export, serialize, and load LangChain Document chunks
to and from structured JSON format for caching, inspection, and downstream pipelines.
"""

from datetime import datetime, timezone
import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

from langchain_core.documents import Document

logger = logging.getLogger(__name__)


def chunk_to_dict(doc: Document, index: Optional[int] = None) -> Dict[str, Any]:
    """
    Convert a single LangChain Document chunk into a JSON-serializable dictionary.
    """
    return {
        "id": f"chunk_{index:04d}" if index is not None else None,
        "content": doc.page_content,
        "metadata": doc.metadata or {},
        "character_count": len(doc.page_content),
    }


def dict_to_chunk(data: Dict[str, Any]) -> Document:
    """
    Convert a serialized dictionary back into a LangChain Document.
    """
    content = str(data.get("content") or data.get("text") or data.get("page_content") or "")
    metadata = dict(data.get("metadata", {}))
    return Document(page_content=content, metadata=metadata)


def save_chunks_to_json(
    chunks: List[Document],
    output_path: Union[str, Path] = "data/chunks.json",
    indent: int = 2,
    include_summary: bool = True,
) -> Path:
    """
    Save a list of LangChain Document chunks to a structured JSON file.

    Args:
        chunks: List of LangChain Document objects.
        output_path: Target JSON file path (e.g. 'data/chunks.json').
        indent: Indentation spaces for human-readable formatting.
        include_summary: If True, wraps chunks in an object containing metadata
                         summary (total_chunks, sources, generated_at).

    Returns:
        Path to the saved JSON file.
    """
    out_file = Path(output_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)

    records = [chunk_to_dict(chunk, index=i) for i, chunk in enumerate(chunks)]

    if include_summary:
        sources = sorted(list({str(c.metadata.get("source", "unknown")) for c in chunks}))
        content_types = sorted(list({str(c.metadata.get("content_type", c.metadata.get("doc_type", "unknown"))) for c in chunks}))
        payload: Dict[str, Any] = {
            "total_chunks": len(records),
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "sources": sources,
            "content_types": content_types,
            "chunks": records,
        }
    else:
        payload = records  # type: ignore

    with out_file.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=indent, ensure_ascii=False)

    logger.info(f"Saved {len(records)} chunks to JSON: {out_file.resolve()}")
    return out_file


def load_chunks_from_json(input_path: Union[str, Path] = "data/chunks.json") -> List[Document]:
    """
    Load LangChain Document chunks from a saved JSON file.

    Handles both raw list of chunks and summary payload format.

    Args:
        input_path: Path to the JSON file.

    Returns:
        List of LangChain Document objects.
    """
    path = Path(input_path)
    if not path.is_file():
        raise FileNotFoundError(f"Chunks JSON file not found: {path}")

    with path.open("r", encoding="utf-8") as f:
        data = json.load(f)

    if isinstance(data, dict):
        raw_chunks = data.get("chunks", [])
    elif isinstance(data, list):
        raw_chunks = data
    else:
        raise ValueError(f"Invalid JSON format in {path}: expected dict or list.")

    return [dict_to_chunk(item) for item in raw_chunks]
