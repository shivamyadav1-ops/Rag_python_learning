"""
Multi-Document Ingestion Main Entry Point.

This module imports and re-exports all format-specific ingestion loaders,
cleaners, dispatchers, and chunk storage utilities from the `src.ingest` package.
"""

import sys
from pathlib import Path

# Ensure project root is in sys.path when invoked directly as a script
_project_root = str(Path(__file__).resolve().parent.parent)
if _project_root not in sys.path:
    sys.path.insert(0, _project_root)

from src.ingest.dispatcher import load_document, load_multi_documents
from src.ingest.docx import load_docx
from src.ingest.email import load_email
from src.ingest.image import load_image, load_image_ocr
from src.ingest.pdf import load_pdf
from src.ingest.storage import (
    chunk_to_dict,
    dict_to_chunk,
    load_chunks_from_json,
    save_chunks_to_json,
)
from src.ingest.text import load_transcripts, load_txt
from src.ingest.utils import clean_html, clean_text, clean_transcript
from src.ingest.vision import describe_image

__all__ = [
    "load_pdf",
    "load_docx",
    "load_image",
    "load_image_ocr",
    "describe_image",
    "load_email",
    "load_txt",
    "load_transcripts",
    "load_document",
    "load_multi_documents",
    "save_chunks_to_json",
    "load_chunks_from_json",
    "chunk_to_dict",
    "dict_to_chunk",
    "clean_text",
    "clean_transcript",
    "clean_html",
]


if __name__ == "__main__":
    from langchain_text_splitters import RecursiveCharacterTextSplitter

    print("Testing Multi-Document Ingestion & Chunk Storage to JSON...\n")

    # 1. Ingest all documents
    all_docs = load_multi_documents(folder="data")
    print(f"Loaded {len(all_docs)} raw documents from 'data/' directory.")

    # 2. Chunk documents
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=750,
        chunk_overlap=100,
        separators=["\n\n### ", "\n\n", "\n", " ", ""]
    )
    chunks = splitter.split_documents(all_docs)
    print(f"Generated {len(chunks)} chunks.")

    # 3. Save chunks to JSON format
    json_path = save_chunks_to_json(chunks, output_path="data/chunks.json")
    print(f"Successfully saved all chunks to JSON at: {json_path}")

    # 4. Verify loading chunks from JSON
    loaded_chunks = load_chunks_from_json(json_path)
    print(f"Successfully verified loading {len(loaded_chunks)} chunks from JSON.\n")

    if loaded_chunks:
        print("Sample Chunk (JSON format):")
        import json
        sample = chunk_to_dict(loaded_chunks[0], index=0)
        print(json.dumps(sample, indent=2)[:400] + "\n...")