"""
Multi-Document Ingestion Package for RAG Pipelines.

Supported Formats & Modules:
- PDF (src.ingest.pdf)           : PyMuPDF page text, tables (Markdown + JSON rows), flowchart OCR
- DOCX (src.ingest.docx)         : Word documents via python-docx & zero-dependency XML parsing
- Images (src.ingest.image)      : Flowcharts and diagram OCR via PyMuPDF / Tesseract
- Emails (src.ingest.email)      : RFC 822/5322 .eml/.msg parsing (headers, plain/HTML body, attachments)
- Transcripts (src.ingest.text)  : Video/audio transcripts with timestamp stripping, plain text, markdown
- Dispatcher (src.ingest.dispatcher): Auto-detection dispatcher and batch folder scanner
- Storage (src.ingest.storage)   : Chunk serialization, saving and loading to/from JSON
- Utils (src.ingest.utils)       : Text and HTML cleaning utilities
"""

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
from src.ingest.cloudinary_uploader import (
    get_cloudinary_status,
    is_cloudinary_configured,
    upload_image_to_cloudinary,
)
from src.ingest.utils import clean_html, clean_text, clean_transcript
from src.ingest.vision import describe_image

__all__ = [
    "load_pdf",
    "load_docx",
    "load_image",
    "load_image_ocr",
    "describe_image",
    "upload_image_to_cloudinary",
    "is_cloudinary_configured",
    "get_cloudinary_status",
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
