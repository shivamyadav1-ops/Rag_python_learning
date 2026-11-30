"""Image validation, decoding, preprocessing, and normalization utilities."""

from __future__ import annotations

from dataclasses import dataclass
from io import BytesIO
from pathlib import Path
import re
from typing import Sequence
import warnings

import cv2
import numpy as np
from PIL import (
    Image,
    ImageOps,
    UnidentifiedImageError,
)

from app.core.config import Settings, settings


# ───────────────────────── Exceptions ─────────────────────────


class ImageValidationError(Exception):
    """Raised when an uploaded image fails validation."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code
        self.message = message


# ───────────────────── Data containers ────────────────────────


@dataclass(frozen=True)
class ValidatedImage:
    """Validated image together with its metadata."""

    filename: str
    image_format: str
    width: int
    height: int
    size_bytes: int
    bgr_image: np.ndarray


@dataclass(frozen=True)
class PreprocessedImage:
    """Image after resizing / normalising for inference."""

    bgr_resized: np.ndarray        # resized BGR for YOLO
    gray: np.ndarray               # grayscale (for OCR pre-pass)
    ocr_variants: list[np.ndarray] # additional OCR-tuned images
    original_width: int
    original_height: int
    resized_width: int
    resized_height: int
    scale_x: float                 # original_w / resized_w
    scale_y: float                 # original_h / resized_h


# ──────────────── Extension ↔ format mapping ──────────────────

EXTENSION_FORMATS: dict[str, str] = {
    ".jpg": "JPEG",
    ".jpeg": "JPEG",
    ".png": "PNG",
    ".webp": "WEBP",
}


# ───────────────────── Helper functions ───────────────────────


def sanitize_filename(filename: str | None) -> str:
    """Convert an uploaded filename into a safe basename.

    Strips directory components, removes unsafe characters, and
    ensures at least a default name is returned.
    """
    if not filename:
        return "upload"

    # Remove directory components (handles both / and \\).
    base = Path(filename.replace("\\", "/")).name

    # Allow only safe filename characters.
    cleaned = re.sub(r"[^A-Za-z0-9._-]", "_", base)
    cleaned = cleaned.strip("._")

    return cleaned or "upload"


# ───────────────────── Validation ─────────────────────────────


def validate_image_bytes(
    data: bytes,
    filename: str | None = None,
    cfg: Settings = settings,
) -> ValidatedImage:
    """Validate uploaded image bytes and decode them into BGR format.

    Performs the following checks in order:

    1.  Empty-file check.
    2.  Compressed-size check against ``cfg.max_upload_bytes``.
    3.  Filename sanitisation.
    4.  Extension allow-list check.
    5.  Format detection + ``Image.verify()`` integrity check.
    6.  Format allow-list check.
    7.  Extension ↔ actual-format consistency check.
    8.  Animated-image rejection.
    9.  EXIF orientation handling + dimension extraction.
    10. Pixel-count limit check.
    11. Alpha-channel compositing (transparent → white background).
    12. RGB → BGR conversion for OpenCV.

    Returns
    -------
    ValidatedImage
        Contains metadata and a BGR NumPy array.

    Raises
    ------
    ImageValidationError
        If any validation or decoding step fails.
    """

    # ── 1. Empty file ──────────────────────────────────────────
    if not data:
        raise ImageValidationError("INVALID_IMAGE", "Uploaded file is empty.")

    # ── 2. Compressed file size ────────────────────────────────
    if len(data) > cfg.max_upload_bytes:
        raise ImageValidationError(
            "FILE_TOO_LARGE",
            f"File size exceeds the {cfg.max_upload_mb} MB limit.",
        )

    # ── 3. Sanitise filename ───────────────────────────────────
    safe_name = sanitize_filename(filename)
    extension = Path(safe_name).suffix.lower()

    # ── 4. Extension allow-list ────────────────────────────────
    if extension and extension not in cfg.allowed_extensions:
        raise ImageValidationError(
            "INVALID_FILE_TYPE",
            (
                f"Unsupported extension '{extension}'. "
                f"Allowed: {', '.join(sorted(cfg.allowed_extensions))}."
            ),
        )

    # ── 5. Probe actual format + verify integrity ──────────────
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", Image.DecompressionBombWarning)
            with Image.open(BytesIO(data)) as probe:
                image_format = (probe.format or "").upper()
                probe.verify()

    except Image.DecompressionBombError as exc:
        raise ImageValidationError(
            "IMAGE_TOO_LARGE",
            "Image exceeds Pillow's decompression safety limit.",
        ) from exc

    except (
        Image.DecompressionBombWarning,
        UnidentifiedImageError,
        OSError,
        ValueError,
    ) as exc:
        # DecompressionBombWarning is promoted to error above, so if
        # it leaks through, treat it as IMAGE_TOO_LARGE; the rest are
        # genuinely invalid data.
        if isinstance(exc, Image.DecompressionBombWarning):
            raise ImageValidationError(
                "IMAGE_TOO_LARGE",
                "Image exceeds Pillow's decompression safety limit.",
            ) from exc
        raise ImageValidationError(
            "INVALID_IMAGE",
            "Uploaded file is corrupted or is not a valid image.",
        ) from exc

    # ── 6. Format allow-list ───────────────────────────────────
    if image_format not in cfg.allowed_formats:
        raise ImageValidationError(
            "INVALID_FILE_TYPE",
            (
                f"Unsupported image format '{image_format}'. "
                f"Allowed: {', '.join(sorted(cfg.allowed_formats))}."
            ),
        )

    # ── 7. Extension ↔ format consistency ──────────────────────
    expected_format = EXTENSION_FORMATS.get(extension)
    if extension and expected_format and expected_format != image_format:
        raise ImageValidationError(
            "INVALID_FILE_TYPE",
            "File extension does not match the actual image format.",
        )

    # ── 8-12. Decode, orient, validate, convert ───────────────
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", Image.DecompressionBombWarning)

            with Image.open(BytesIO(data)) as img:

                # 8. Reject animated images (GIF, APNG, animated WebP).
                if getattr(img, "is_animated", False):
                    raise ImageValidationError(
                        "INVALID_IMAGE",
                        "Animated images are not supported.",
                    )

                # 9. Apply EXIF orientation first, then read dimensions.
                oriented = ImageOps.exif_transpose(img)
                width, height = oriented.size

                if width <= 0 or height <= 0:
                    raise ImageValidationError(
                        "INVALID_IMAGE",
                        "Image has invalid dimensions.",
                    )

                # 10. Pixel-count limit.
                if width * height > cfg.max_image_pixels:
                    raise ImageValidationError(
                        "IMAGE_TOO_LARGE",
                        (
                            f"Image pixel count ({width * height}) "
                            f"exceeds the configured limit "
                            f"({cfg.max_image_pixels})."
                        ),
                    )

                # 11. Convert to RGB.
                # For images with an alpha channel, composite onto a
                # white background so transparent areas become white.
                if oriented.mode in ("RGBA", "LA") or (
                    oriented.mode == "P"
                    and "transparency" in oriented.info
                ):
                    rgba = oriented.convert("RGBA")
                    background = Image.new(
                        "RGBA", rgba.size, (255, 255, 255, 255)
                    )
                    oriented = Image.alpha_composite(
                        background, rgba
                    ).convert("RGB")
                else:
                    oriented = oriented.convert("RGB")

                # 12. RGB → BGR for OpenCV.
                rgb_array = np.asarray(oriented)
                bgr_image = cv2.cvtColor(rgb_array, cv2.COLOR_RGB2BGR)

    except ImageValidationError:
        raise  # pass through without wrapping

    except Image.DecompressionBombError as exc:
        raise ImageValidationError(
            "IMAGE_TOO_LARGE",
            "Image exceeds Pillow's decompression safety limit.",
        ) from exc

    except (
        Image.DecompressionBombWarning,
        UnidentifiedImageError,
        OSError,
        ValueError,
    ) as exc:
        if isinstance(exc, Image.DecompressionBombWarning):
            raise ImageValidationError(
                "IMAGE_TOO_LARGE",
                "Image exceeds Pillow's decompression safety limit.",
            ) from exc
        raise ImageValidationError(
            "INVALID_IMAGE",
            "Failed to decode image pixel data.",
        ) from exc

    # ── 13. Return ─────────────────────────────────────────────
    return ValidatedImage(
        filename=safe_name,
        image_format=image_format,
        width=width,
        height=height,
        size_bytes=len(data),
        bgr_image=bgr_image,
    )


# ────────────────────── Pre-processing ────────────────────────


def resize_aspect_ratio(
    image: np.ndarray,
    target_size: int = 640,
) -> np.ndarray:
    """Resize *image* so its longest edge equals *target_size*.

    Preserves aspect ratio.  Uses INTER_AREA when down-scaling and
    INTER_LINEAR when up-scaling.
    """
    h, w = image.shape[:2]
    scale = target_size / max(h, w)

    if scale == 1.0:
        return image.copy()

    interp = cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR
    new_w = max(1, int(round(w * scale)))
    new_h = max(1, int(round(h * scale)))
    return cv2.resize(image, (new_w, new_h), interpolation=interp)


def build_ocr_variants(gray: np.ndarray) -> list[np.ndarray]:
    """Create a small set of contrast-enhanced greyscale images for OCR.

    Returns a list of images:

    * **CLAHE** – Adaptive histogram equalisation.
    * **Binary** – Otsu's threshold binarisation.
    * **Sharpened** – Unsharp-mask via Gaussian blur.
    """
    variants: list[np.ndarray] = []

    # CLAHE
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    variants.append(clahe.apply(gray))

    # Otsu binarisation
    _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    variants.append(binary)

    # Unsharp-mask sharpening
    blurred = cv2.GaussianBlur(gray, (0, 0), sigmaX=3)
    sharpened = cv2.addWeighted(gray, 1.5, blurred, -0.5, 0)
    variants.append(sharpened)

    return variants


def preprocess_image(
    validated: ValidatedImage,
    cfg: Settings = settings,
) -> PreprocessedImage:
    """Resize and normalise a *ValidatedImage* for inference.

    Steps:

    1. Resize the BGR image (longest edge → ``cfg.target_size``).
    2. Compute greyscale + OCR variants.
    3. Record scale factors for mapping detections back to originals.

    Returns
    -------
    PreprocessedImage
    """
    bgr_resized = resize_aspect_ratio(validated.bgr_image, cfg.target_size)
    rh, rw = bgr_resized.shape[:2]

    gray = cv2.cvtColor(bgr_resized, cv2.COLOR_BGR2GRAY)
    ocr_variants = build_ocr_variants(gray)

    return PreprocessedImage(
        bgr_resized=bgr_resized,
        gray=gray,
        ocr_variants=ocr_variants,
        original_width=validated.width,
        original_height=validated.height,
        resized_width=rw,
        resized_height=rh,
        scale_x=validated.width / rw,
        scale_y=validated.height / rh,
    )
