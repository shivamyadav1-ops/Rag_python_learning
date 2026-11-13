"""
PDF ingestion module using PyMuPDF (fitz).
Supports:
1. Narrative page text with OCR fallback for scanned pages
2. Table extraction (Markdown tables + row-level JSON chunks with column attributes)
3. Embedded flowchart and diagram image OCR
"""
import io
import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Union
import pymupdf
from langchain_core.documents import Document
from src.ingest.cloudinary_uploader import upload_image_to_cloudinary
from src.ingest.utils import clean_text
from src.ingest.vision import describe_image
logger = logging.getLogger(__name__)
def load_pdf(
    path: Union[str, Path],
    ocr_fallback: bool = True,
    extract_tables: bool = True,
    table_as_json_rows: bool = True,
    table_as_markdown: bool = True,
    ocr_embedded_images: bool = True,
) -> List[Document]:
    """
    Extract text, tables, and embedded flowchart/diagram images from a PDF file using PyMuPDF.
    Extraction features:
    1. Standard narrative text: Extracted per page with scanned page OCR fallback.
    2. Tables (Structured & Entity Chunking):
    - Full Markdown table chunks (for overview and multi-row comparisons)
    - Row-level JSON chunks with column attributes as keys (for exact entity retrieval)
    3. Embedded Diagrams & Flowcharts:
    - Detects embedded graphics and applies OCR to transcribe flowchart steps into text chunks.
    Args:
        path: Filepath to the PDF document.
        ocr_fallback: If True, attempts OCR on scanned/empty pages that contain no selectable text.
        extract_tables: If True, identifies and extracts tables.
        table_as_json_rows: If True, produces individual JSON chunks for each row with column attributes.
        table_as_markdown: If True, produces a complete Markdown table chunk.
        ocr_embedded_images: If True, extracts and OCRs embedded flowchart/diagram images.
    Returns:
        List of Document objects with extracted text, table chunks, and diagram transcriptions.
    """
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"PDF file not found: {path}")
    docs: List[Document] = []
    # Open PDF document using PyMuPDF
    with pymupdf.open(str(path)) as pdf_doc:
        total_pages = len(pdf_doc)
        for page_num in range(total_pages):
            page = pdf_doc[page_num]
            # ----------------------------------------------------------------
            # 1. Extract standard selectable narrative text
            # ----------------------------------------------------------------
            raw_text = page.get_text("text")
            page_text: str = raw_text if isinstance(raw_text, str) else str(raw_text or "")
            # Fallback for scanned pages: if page has no text, attempt OCR
            if not page_text.strip() and ocr_fallback:
                try:
                    # Attempt PyMuPDF's built-in OCR textpage
                    ocr_page = page.get_textpage_ocr(language="eng", full=True)
                    ocr_text = page.get_text(textpage=ocr_page)
                    page_text = ocr_text if isinstance(ocr_text, str) else str(ocr_text or "")
                except Exception as ocr_err:
                    logger.debug(
                        f"PyMuPDF OCR skipped for {path.name} page {page_num + 1}: {ocr_err}"
                    )
            cleaned_content = clean_text(page_text)
            if cleaned_content:
                docs.append(Document(
                    page_content=cleaned_content,
                    metadata={
                        "source": path.name,
                        "file_path": str(path.resolve()),
                        "doc_type": "pdf",
                        "content_type": "text",
                        "page": page_num + 1,
                        "total_pages": total_pages,
                    }
                ))
            # ----------------------------------------------------------------
            # 2. Extract tables (Markdown tables & Row-level JSON chunks)
            # ----------------------------------------------------------------
            if extract_tables:
                try:
                    table_finder = page.find_tables()
                    if table_finder and table_finder.tables:
                        for t_idx, table in enumerate(table_finder.tables, start=1):
                            extracted_table = table.extract()
                            if not extracted_table or len(extracted_table) == 0:
                                continue
                            # A. Full Markdown Table chunk (for broad table overview & comparison)
                            if table_as_markdown:
                                md_table = table.to_markdown()
                                if md_table and md_table.strip():
                                    table_title = f"Table {t_idx} (Page {page_num + 1})"
                                    docs.append(Document(
                                        page_content=f"### {table_title}\n{md_table.strip()}",
                                        metadata={
                                            "source": path.name,
                                            "file_path": str(path.resolve()),
                                            "doc_type": "pdf",
                                            "content_type": "table_markdown",
                                            "table_index": t_idx,
                                            "page": page_num + 1,
                                            "total_pages": total_pages,
                                        }
                                    ))
                            # B. Row-as-JSON chunks (column headers as keys for each row)
                            if table_as_json_rows and len(extracted_table) > 1:
                                raw_headers = extracted_table[0]
                                headers = [
                                    str(h).strip() if h is not None and str(h).strip() else f"column_{c_i + 1}"
                                    for c_i, h in enumerate(raw_headers)
                                ]
                                for r_idx, row in enumerate(extracted_table[1:], start=1):
                                    row_dict: Dict[str, Any] = {
                                        "_table": f"Table {t_idx}",
                                        "_page": page_num + 1,
                                        "_source": path.name,
                                    }
                                    has_data = False
                                    for h, val in zip(headers, row):
                                        cell_str = str(val).strip() if val is not None else ""
                                        row_dict[h] = cell_str
                                        if cell_str:
                                            has_data = True
                                    if has_data:
                                        row_json = json.dumps(row_dict, indent=2, ensure_ascii=False)
                                        docs.append(Document(
                                            page_content=row_json,
                                            metadata={
                                                "source": path.name,
                                                "file_path": str(path.resolve()),
                                                "doc_type": "pdf",
                                                "content_type": "table_row_json",
                                                "table_index": t_idx,
                                                "row_index": r_idx,
                                                "page": page_num + 1,
                                                "total_pages": total_pages,
                                            }
                                        ))
                except Exception as tab_err:
                    logger.debug(f"Table extraction skipped for {path.name} page {page_num + 1}: {tab_err}")
            # ----------------------------------------------------------------
            # 3. Extract and OCR embedded flowchart / diagram images
            # ----------------------------------------------------------------
            if ocr_embedded_images:
                try:
                    for img_idx, img_info in enumerate(page.get_images(), start=1):
                        xref = img_info[0]
                        base_image = pdf_doc.extract_image(xref)
                        img_bytes = base_image.get("image")
                        img_width = int(base_image.get("width", 0))
                        img_height = int(base_image.get("height", 0))
                        img_ext = str(base_image.get("ext", "png"))
                        # Skip tiny icons, logos, bullets (< 100x100)
                        if not img_bytes or img_width < 100 or img_height < 100:
                            continue

                        # Upload embedded figure to Cloudinary
                        cld_figure_url: Optional[str] = None
                        try:
                            cld_figure_url = upload_image_to_cloudinary(
                                img_bytes,
                                folder="rag_pdf_figures",
                                public_id=f"{path.stem}_p{page_num + 1}_img{img_idx}",
                            )
                        except Exception as cld_err:
                            logger.debug(f"Cloudinary upload skipped for {path.name} p{page_num + 1} img{img_idx}: {cld_err}")

                        extracted_diagram_text = ""

                        # Attempt 1: Multimodal Vision Model
                        try:
                            v_desc = describe_image(img_bytes)
                            if v_desc and v_desc.strip():
                                extracted_diagram_text = v_desc.strip()
                        except Exception as v_err:
                            logger.debug(f"Vision description skipped for embedded image: {v_err}")

                        # Attempt 2: PyMuPDF OCR on embedded image bytes
                        if not extracted_diagram_text:
                            try:
                                with pymupdf.open(stream=img_bytes, filetype=img_ext) as img_stream_doc:
                                    if len(img_stream_doc) > 0:
                                        img_page = img_stream_doc[0]
                                        ocr_p = img_page.get_textpage_ocr(language="eng", full=True)
                                        raw_diag = img_page.get_text(textpage=ocr_p)
                                        extracted_diagram_text = raw_diag if isinstance(raw_diag, str) else str(raw_diag or "")
                            except Exception as p_err:
                                logger.debug(f"PyMuPDF embedded image OCR skipped: {p_err}")

                        # Attempt 3: pytesseract fallback
                        if not extracted_diagram_text.strip():
                            try:
                                import pytesseract  # type: ignore
                                from PIL import Image  # type: ignore
                                with Image.open(io.BytesIO(img_bytes)) as pil_img:
                                    raw_tess = pytesseract.image_to_string(pil_img, lang="eng")
                                    extracted_diagram_text = raw_tess if isinstance(raw_tess, str) else str(raw_tess or "")
                            except Exception:
                                pass

                        cleaned_diagram = clean_text(extracted_diagram_text)
                        if cleaned_diagram:
                            content_parts = []
                            if cld_figure_url:
                                content_parts.append(f"![Figure: Page {page_num + 1}, Image {img_idx}]({cld_figure_url})")
                                content_parts.append(f"**Image CDN Link**: {cld_figure_url}")
                            content_parts.append(
                                f"### Flowchart / Diagram (Page {page_num + 1}, Image {img_idx}):\n"
                                f"{cleaned_diagram}"
                            )
                            diagram_content = "\n\n".join(content_parts)

                            docs.append(Document(
                                page_content=diagram_content,
                                metadata={
                                    "source": path.name,
                                    "file_path": str(path.resolve()),
                                    "doc_type": "pdf",
                                    "content_type": "flowchart",
                                    "image_url": cld_figure_url or "",
                                    "cloudinary_url": cld_figure_url or "",
                                    "page": page_num + 1,
                                    "image_index": img_idx,
                                    "width": img_width,
                                    "height": img_height,
                                    "total_pages": total_pages,
                                }
                            ))
                except Exception as img_ocr_err:
                    logger.debug(f"Embedded image extraction skipped for {path.name} page {page_num + 1}: {img_ocr_err}")
    return docs
