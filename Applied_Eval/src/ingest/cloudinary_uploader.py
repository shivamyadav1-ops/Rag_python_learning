"""
Cloudinary Image Storage & CDN Integration Module.

Provides seamless upload and caching for:
1. Ingested flowcharts, architectural diagrams, and figures.
2. Scanned documents and table screenshots.
3. Extracted embedded figures from PDFs and DOCX files.

Returns secure HTTPS URLs from Cloudinary for embedding in RAG chunks
and visual display during retrieval.
"""

import hashlib
import io
import json
import logging
import os
import sys
from pathlib import Path
from typing import Any, Dict, Optional, Tuple, Union

from dotenv import load_dotenv
from PIL import Image

load_dotenv()


def _sanitize_env() -> None:
    """Clean malformed CLOUDINARY_URL and evict any broken cloudinary module."""
    raw_url = os.environ.get("CLOUDINARY_URL")
    if raw_url:
        val = raw_url.strip().strip("'\"")
        while "=" in val and (val.startswith("CLOUDINARY_URL=") or val.startswith("export ")):
            val = val.split("=", 1)[1].strip().strip("'\"")
        if val.startswith("cloudinary://"):
            os.environ["CLOUDINARY_URL"] = val
        else:
            del os.environ["CLOUDINARY_URL"]

    # Evict corrupted partial cloudinary module if it failed previously in this process
    if "cloudinary" in sys.modules and not hasattr(sys.modules["cloudinary"], "config"):
        del sys.modules["cloudinary"]


_sanitize_env()

logger = logging.getLogger(__name__)

CACHE_DIR = Path("data/.cache")
CLOUDINARY_CACHE_FILE = CACHE_DIR / "cloudinary_cache.json"


def _get_cloudinary_cache() -> Dict[str, Any]:
    """Load local Cloudinary URL cache to avoid redundant re-uploads."""
    if CLOUDINARY_CACHE_FILE.is_file():
        try:
            return json.loads(CLOUDINARY_CACHE_FILE.read_text(encoding="utf-8"))
        except Exception as e:
            logger.debug(f"Could not load Cloudinary cache: {e}")
    return {}


def _save_cloudinary_cache(cache: Dict[str, Any]) -> None:
    """Save Cloudinary URL cache to disk."""
    try:
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        CLOUDINARY_CACHE_FILE.write_text(
            json.dumps(cache, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
    except Exception as e:
        logger.debug(f"Could not save Cloudinary cache: {e}")


def _clean_cloudinary_url(raw_url: Optional[str]) -> Optional[str]:
    """Sanitize and validate a raw CLOUDINARY_URL string."""
    if not raw_url:
        return None
    url = raw_url.strip().strip("'\"")
    while "=" in url and (url.startswith("CLOUDINARY_URL=") or url.startswith("export ")):
        url = url.split("=", 1)[1].strip().strip("'\"")
    return url if url.startswith("cloudinary://") else None


def is_cloudinary_configured() -> bool:
    """Check if valid Cloudinary credentials exist in environment variables."""
    # Option A: CLOUDINARY_URL
    if _clean_cloudinary_url(os.getenv("CLOUDINARY_URL")):
        return True

    # Option B: Individual credentials
    cloud_name = os.getenv("CLOUDINARY_CLOUD_NAME")
    api_key = os.getenv("CLOUDINARY_API_KEY")
    api_secret = os.getenv("CLOUDINARY_API_SECRET")

    return bool(cloud_name and api_key and api_secret)


def get_cloudinary_status() -> Dict[str, Any]:
    """Return status dictionary describing Cloudinary setup."""
    configured = is_cloudinary_configured()
    cloud_name = os.getenv("CLOUDINARY_CLOUD_NAME")
    clean_url = _clean_cloudinary_url(os.getenv("CLOUDINARY_URL"))
    if not cloud_name and clean_url:
        try:
            cloud_name = clean_url.split("@")[-1].split("/")[0]
        except Exception:
            cloud_name = "configured_via_url"

    return {
        "configured": configured,
        "cloud_name": cloud_name or "Not configured",
        "has_api_key": bool(os.getenv("CLOUDINARY_API_KEY") or clean_url),
    }


def _init_cloudinary() -> bool:
    """Initialize Cloudinary configuration from environment variables."""
    _sanitize_env()
    try:
        if "cloudinary" in sys.modules and not hasattr(sys.modules["cloudinary"], "config"):
            del sys.modules["cloudinary"]

        import cloudinary

        clean_url = _clean_cloudinary_url(os.getenv("CLOUDINARY_URL"))
        if clean_url:
            cloudinary.config(cloudinary_url=clean_url)
            return True

        cloud_name = os.getenv("CLOUDINARY_CLOUD_NAME")
        api_key = os.getenv("CLOUDINARY_API_KEY")
        api_secret = os.getenv("CLOUDINARY_API_SECRET")

        if cloud_name and api_key and api_secret:
            cloudinary.config(
                cloud_name=cloud_name,
                api_key=api_key,
                api_secret=api_secret,
                secure=True,
            )
            return True

        return False
    except Exception as e:
        logger.warning(f"Failed to configure Cloudinary: {e}")
        return False


def _to_bytes_and_hash(
    image_input: Union[str, Path, bytes, Image.Image],
) -> Tuple[bytes, str, str]:
    """
    Convert image input into bytes, calculate SHA256, and determine extension/format.

    Returns:
        (image_bytes, sha256_hash, ext)
    """
    if isinstance(image_input, (str, Path)):
        p = Path(image_input)
        if not p.is_file():
            raise FileNotFoundError(f"Image file does not exist: {p}")
        img_bytes = p.read_bytes()
        ext = p.suffix.lstrip(".").lower() or "png"
    elif isinstance(image_input, bytes):
        img_bytes = image_input
        ext = "png"
    elif isinstance(image_input, Image.Image):
        buf = io.BytesIO()
        img_format = image_input.format or "PNG"
        image_input.save(buf, format=img_format)
        img_bytes = buf.getvalue()
        ext = img_format.lower()
    else:
        raise ValueError(f"Unsupported image input type: {type(image_input)}")

    img_hash = hashlib.sha256(img_bytes).hexdigest()
    return img_bytes, img_hash, ext


def upload_image_to_cloudinary(
    image_input: Union[str, Path, bytes, Image.Image],
    public_id: Optional[str] = None,
    folder: str = "rag_figures",
    use_cache: bool = True,
) -> Optional[str]:
    """
    Upload an image to Cloudinary and return its secure HTTPS CDN URL.

    Features:
    - On-disk deduplication cache by SHA256 hash (never re-uploads identical images).
    - Accepts file paths, raw bytes, or PIL Image instances.
    - Gracefully returns None if Cloudinary is not configured, logging instructions.

    Args:
        image_input: File path, bytes, or PIL Image.
        public_id: Optional custom public identifier in Cloudinary.
        folder: Cloudinary asset folder (defaults to 'rag_figures').
        use_cache: Whether to use local SHA256 cache (defaults to True).

    Returns:
        Secure HTTPS Cloudinary URL (e.g. 'https://res.cloudinary.com/...'), or None.
    """
    try:
        img_bytes, img_hash, ext = _to_bytes_and_hash(image_input)
    except Exception as prep_err:
        logger.warning(f"Could not prepare image for Cloudinary upload: {prep_err}")
        return None

    # Check cache first
    cache_key = f"{img_hash}:{folder}"
    if use_cache:
        cache = _get_cloudinary_cache()
        if cache_key in cache:
            cached_url = cache[cache_key].get("secure_url") or cache[cache_key].get("url")
            if cached_url:
                logger.info(f"Using cached Cloudinary URL for image {img_hash[:8]}...")
                return cached_url

    # Check Cloudinary configuration
    if not is_cloudinary_configured():
        logger.info(
            "Cloudinary is not configured. Set CLOUDINARY_URL or "
            "(CLOUDINARY_CLOUD_NAME, CLOUDINARY_API_KEY, CLOUDINARY_API_SECRET) in .env "
            "to automatically host images on Cloudinary."
        )
        return None

    if not _init_cloudinary():
        return None

    try:
        import cloudinary.uploader

        # Target public ID
        target_public_id = public_id or f"fig_{img_hash[:12]}"

        upload_result = cloudinary.uploader.upload(
            img_bytes,
            folder=folder,
            public_id=target_public_id,
            resource_type="image",
            overwrite=True,
        )

        secure_url = upload_result.get("secure_url") or upload_result.get("url")
        if secure_url:
            logger.info(f"Successfully uploaded image to Cloudinary: {secure_url}")
            if use_cache:
                cache = _get_cloudinary_cache()
                cache[cache_key] = {
                    "secure_url": secure_url,
                    "public_id": upload_result.get("public_id"),
                    "version": upload_result.get("version"),
                    "format": upload_result.get("format"),
                }
                _save_cloudinary_cache(cache)
            return secure_url

    except Exception as upload_err:
        logger.warning(f"Cloudinary upload failed: {upload_err}")

    return None
