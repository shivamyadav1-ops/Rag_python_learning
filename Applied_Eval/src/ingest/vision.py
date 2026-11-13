"""
Multimodal Vision Analysis Module.

Extracts rich, structured semantic descriptions from:
1. Flowcharts, architecture diagrams, charts, and process figures.
2. Scanned document pages, forms, and slides.
3. Embedded figures in PDFs and standalone image uploads.

Generates high-fidelity textual representations suitable for embedding,
vector search, and RAG chunk retrieval.
"""

import base64
import hashlib
import io
import json
import logging
import os
from pathlib import Path
from typing import Optional, Union

from dotenv import load_dotenv
from PIL import Image

load_dotenv()

logger = logging.getLogger(__name__)

# Default vision model configuration
DEFAULT_NVIDIA_BASE_URL = os.getenv("NVIDIA_BASE_URL", "https://integrate.api.nvidia.com/v1")
DEFAULT_VISION_MODEL = os.getenv("VISION_MODEL", "meta/llama-3.2-11b-vision-instruct")
CACHE_DIR = Path("data/.cache")
CACHE_FILE = CACHE_DIR / "vision_cache.json"

DEFAULT_DIAGRAM_PROMPT = """Analyze this diagram, flowchart, table, architecture figure, or scanned page in detail.
Provide a clear, structured explanation so this document can be retrieved and accurately queried in a RAG knowledge base:

1. **Title & Overview**: What does this image depict? State the title or main subject.
2. **Structural Breakdown & Workflow**:
   - If a flowchart/process: List all steps in order with arrows, decisions, and connections.
   - If an architecture diagram: List all components, subsystems, protocols, and data flows.
   - If a table/data chart: List all column headers, row entities, numbers, percentages, FLOPs, parameters, and metrics.
3. **Exact Text & Label Transcription**: Transcribe all visible labels, annotations, captions, and text verbatim.
4. **Key Takeaways & Purpose**: What is the core insight, takeaway, or conclusion illustrated by this figure?

Be comprehensive, factual, and precise."""


def _get_cache() -> dict:
    """Load vision description cache from disk."""
    if CACHE_FILE.is_file():
        try:
            return json.loads(CACHE_FILE.read_text(encoding="utf-8"))
        except Exception as e:
            logger.debug(f"Could not load vision cache: {e}")
    return {}


def _save_cache(cache: dict) -> None:
    """Save vision description cache to disk."""
    try:
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        CACHE_FILE.write_text(json.dumps(cache, indent=2, ensure_ascii=False), encoding="utf-8")
    except Exception as e:
        logger.debug(f"Could not save vision cache: {e}")


def _prepare_image_data(
    image_input: Union[str, Path, bytes, Image.Image],
    max_dimension: int = 1024,
) -> tuple[str, str, int, int]:
    """
    Normalize image input into JPEG base64, computing sha256 and dimensions.

    Returns:
        (b64_string, sha256_hash, width, height)
    """
    pil_img: Image.Image
    if isinstance(image_input, (str, Path)):
        pil_img = Image.open(str(image_input))
    elif isinstance(image_input, bytes):
        pil_img = Image.open(io.BytesIO(image_input))
    else:
        pil_img = image_input

    # Ensure RGB
    if pil_img.mode != "RGB":
        pil_img = pil_img.convert("RGB")

    width, height = pil_img.size

    # Resize if larger than max_dimension to keep API latency low and token count optimal
    if max(width, height) > max_dimension:
        scale = max_dimension / float(max(width, height))
        new_size = (max(1, int(width * scale)), max(1, int(height * scale)))
        pil_img = pil_img.resize(new_size, Image.Resampling.LANCZOS)

    buf = io.BytesIO()
    pil_img.save(buf, format="JPEG", quality=85, optimize=True)
    img_bytes = buf.getvalue()

    b64_str = base64.b64encode(img_bytes).decode("utf-8")
    img_hash = hashlib.sha256(img_bytes).hexdigest()

    return b64_str, img_hash, width, height


def describe_image(
    image_input: Union[str, Path, bytes, Image.Image],
    prompt: Optional[str] = None,
    model: Optional[str] = None,
    use_cache: bool = True,
    timeout: int = 45,
) -> Optional[str]:
    """
    Generate a detailed textual description of an image, diagram, or scanned figure using a vision model.

    Args:
        image_input: File path, bytes, or PIL Image.
        prompt: Optional custom prompt. Defaults to structured diagram analysis prompt.
        model: Vision model identifier. Defaults to NVIDIA vision model.
        use_cache: Whether to check/store in on-disk cache.
        timeout: Request timeout in seconds.

    Returns:
        Structured Markdown text description, or None if vision model failed.
    """
    try:
        b64_str, img_hash, orig_w, orig_h = _prepare_image_data(image_input)
    except Exception as prep_err:
        logger.warning(f"Failed to prepare image for vision analysis: {prep_err}")
        return None

    model_name = model or DEFAULT_VISION_MODEL
    cache_key = f"{img_hash}:{model_name}"

    # Check cache
    if use_cache:
        cache = _get_cache()
        if cache_key in cache:
            logger.info("Retrieved image description from cache.")
            return cache[cache_key]

    analysis_prompt = prompt or DEFAULT_DIAGRAM_PROMPT

    # 1. Attempt Primary: NVIDIA Vision API via OpenAI client
    nvidia_key = os.getenv("NVIDIA_API_KEY")
    if nvidia_key:
        try:
            from openai import OpenAI

            client = OpenAI(
                base_url=DEFAULT_NVIDIA_BASE_URL,
                api_key=nvidia_key,
                timeout=timeout,
            )

            response = client.chat.completions.create(
                model=model_name,
                messages=[
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": analysis_prompt},
                            {
                                "type": "image_url",
                                "image_url": {
                                    "url": f"data:image/jpeg;base64,{b64_str}",
                                    "detail": "high",
                                },
                            },
                        ],
                    }
                ],
                max_tokens=800,
                temperature=0.1,
            )

            desc = response.choices[0].message.content or ""
            desc = desc.strip()
            if desc:
                if use_cache:
                    cache = _get_cache()
                    cache[cache_key] = desc
                    _save_cache(cache)
                return desc

        except Exception as nv_err:
            logger.warning(f"NVIDIA vision model '{model_name}' call failed: {nv_err}")

    # 2. Attempt Fallback: Google Gemini API (if available and configured)
    gemini_key = os.getenv("GEMINI_API_KEY")
    if gemini_key:
        try:
            from google import genai
            from PIL import Image

            g_client = genai.Client(api_key=gemini_key)
            pil_img = Image.open(io.BytesIO(base64.b64decode(b64_str)))
            g_res = g_client.models.generate_content(
                model="gemini-3.8-flash",
                contents=[pil_img, analysis_prompt],
            )
            g_desc = (g_res.text or "").strip()
            if g_desc:
                if use_cache:
                    cache = _get_cache()
                    cache[cache_key] = g_desc
                    _save_cache(cache)
                return g_desc
        except Exception as g_err:
            logger.debug(f"Gemini vision fallback failed: {g_err}")

    return None
