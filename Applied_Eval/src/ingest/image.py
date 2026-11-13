"""
Image and flowchart ingestion module with Multimodal Vision & OCR.

Supports:
1. Multimodal AI Vision description for flowcharts, diagrams, tables, and scanned figures.
2. PyMuPDF OCR (page.get_textpage_ocr()) and Pytesseract OCR fallback.
3. Metadata-rich fallback placeholder if no vision engine or OCR engine is available.
"""

import logging
from pathlib import Path
from typing import List, Optional, Union

import pymupdf
from langchain_core.documents import Document

from src.ingest.cloudinary_uploader import upload_image_to_cloudinary
from src.ingest.utils import clean_text
from src.ingest.vision import describe_image

logger = logging.getLogger(__name__)


def load_image_ocr(
    path: Union[str, Path],
    language: str = "eng",
    use_vision: bool = True,
    vision_prompt: Optional[str] = None,
) -> List[Document]:
    """
    Extract structured descriptions and text from image flowcharts, process diagrams,
    architectural figures, and scanned images.

    Extraction Strategy:
    1. Inspects image dimensions and visual properties via PyMuPDF.
    2. Primary: Multimodal AI Vision (describe_image) generates a rich, structured description
       including title, flowchart steps, arrows, entity breakdowns, and transcribed text.
    3. Secondary: Attempts PyMuPDF / Tesseract OCR if available to supplement any raw strings.
    4. Fallback: If neither vision nor OCR is available, generates an informational placeholder
       with metadata so the ingestion pipeline proceeds gracefully without crashing.

    Args:
        path: Filepath to the image file (.png, .jpg, .jpeg, .webp, .tiff, .bmp).
        language: Tesseract language code (defaults to 'eng').
        use_vision: Whether to use the multimodal vision model (defaults to True).
        vision_prompt: Optional custom prompt for the vision model.

    Returns:
        List containing Document object(s) with extracted description and metadata.
    """
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Image file not found: {path}")

    extracted_sections: List[str] = []
    extraction_methods: List[str] = []
    image_info = {}

    # 1. Open image using PyMuPDF to inspect image properties
    try:
        with pymupdf.open(str(path)) as img_doc:
            if len(img_doc) > 0:
                page = img_doc[0]
                rect = page.rect
                image_info = {
                    "width": int(rect.width),
                    "height": int(rect.height),
                }

                # Attempt PyMuPDF OCR if requested
                try:
                    ocr_page = page.get_textpage_ocr(language=language, full=True)
                    raw_ocr_text = page.get_text(textpage=ocr_page)
                    text = raw_ocr_text if isinstance(raw_ocr_text, str) else str(raw_ocr_text or "")
                    if text.strip():
                        extracted_sections.append(f"### OCR Transcribed Text:\n{text.strip()}")
                        extraction_methods.append("pymupdf_ocr")
                except Exception as p_err:
                    logger.debug(f"PyMuPDF OCR unavailable for {path.name}: {p_err}")

    except Exception as img_err:
        logger.warning(f"Failed to inspect image {path.name} with PyMuPDF: {img_err}")

    # 2. Upload to Cloudinary to obtain persistent CDN image URL
    cloudinary_url: Optional[str] = None
    try:
        cloudinary_url = upload_image_to_cloudinary(path, folder="rag_figures")
        if cloudinary_url:
            extraction_methods.append("cloudinary")
    except Exception as cld_err:
        logger.warning(f"Cloudinary upload failed for {path.name}: {cld_err}")

    # 3. Multimodal AI Vision Analysis (Primary for diagrams, flowcharts, scanned figures)
    if use_vision:
        try:
            vision_desc = describe_image(path, prompt=vision_prompt)
            if vision_desc and vision_desc.strip():
                # Attach Cloudinary image preview and link directly alongside LLM description
                vision_section_parts: List[str] = []
                if cloudinary_url:
                    vision_section_parts.append(f"![Visual Figure / Flowchart: {path.name}]({cloudinary_url})")
                    vision_section_parts.append(f"**Image CDN Link**: {cloudinary_url}")
                vision_section_parts.append(f"### Visual Figure / Flowchart Description ({path.name}):\n{vision_desc.strip()}")

                extracted_sections.insert(0, "\n\n".join(vision_section_parts))
                extraction_methods.append("vision_llm")
        except Exception as v_err:
            logger.warning(f"Vision analysis failed for {path.name}: {v_err}")

    # 4. Pytesseract OCR fallback if neither PyMuPDF OCR nor vision succeeded
    if not extracted_sections:
        try:
            import pytesseract  # type: ignore
            from PIL import Image  # type: ignore

            with Image.open(path) as img:
                raw_tess = pytesseract.image_to_string(img, lang=language)
                text = raw_tess if isinstance(raw_tess, str) else str(raw_tess or "")
                if text.strip():
                    extracted_sections.append(f"### OCR Transcribed Text:\n{text.strip()}")
                    extraction_methods.append("pytesseract")
        except ImportError:
            logger.debug("pytesseract or PIL not installed.")
        except Exception as pytess_err:
            logger.debug(f"pytesseract failed for {path.name}: {pytess_err}")

    # 5. Informational placeholder fallback if completely unavailable
    if not extracted_sections:
        logger.warning(
            f"No vision description or OCR text extracted for '{path.name}'. "
            "Ensure NVIDIA_API_KEY or Tesseract is configured."
        )
        placeholder_parts = [
            f"[Image / Figure: {path.stem}]",
            f"Filename: {path.name}",
            f"Dimensions: {image_info.get('width', 'unknown')}x{image_info.get('height', 'unknown')}",
        ]
        if cloudinary_url:
            placeholder_parts.append(f"Image Link: {cloudinary_url}")
        placeholder_parts.append("Note: Image detected, but no vision model or OCR engine was active to transcribe content.")
        extracted_sections.append("\n".join(placeholder_parts))
        extraction_methods.append("placeholder")

    combined_text = "\n\n".join(extracted_sections)
    cleaned = clean_text(combined_text)

    metadata = {
        "source": path.name,
        "file_path": str(path.resolve()),
        "doc_type": "image",
        "content_type": "flowchart",
        "image_url": cloudinary_url or "",
        "cloudinary_url": cloudinary_url or "",
        "extraction_method": "+".join(extraction_methods) if extraction_methods else "none",
        **image_info,
    }

    return [Document(page_content=cleaned, metadata=metadata)]


# Alias for intuitive importing
load_image = load_image_ocr
