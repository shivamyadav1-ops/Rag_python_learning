"""Application-level settings for AP KAVACH."""

from __future__ import annotations

from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings


# ---------------------------------------------------------------------------
# Project paths
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parents[2]
MODEL_DIR = PROJECT_ROOT / "models" / "detection"
UPLOAD_DIR = PROJECT_ROOT / "uploads"
OUTPUT_DIR = PROJECT_ROOT / "outputs"


class Settings(BaseSettings):
    """Centralised, validated configuration loaded from env / .env."""

    # --- Upload / image constraints -----------------------------------------
    max_upload_mb: int = Field(default=10, description="Maximum upload size in megabytes.")
    max_image_pixels: int = Field(
        default=25_000_000,
        description="Maximum total pixel count (width × height).",
    )
    allowed_extensions: set[str] = Field(
        default={".jpg", ".jpeg", ".png", ".webp"},
        description="Accepted file extensions (lower-case, with dot).",
    )
    allowed_formats: set[str] = Field(
        default={"JPEG", "PNG", "WEBP"},
        description="Accepted Pillow format strings (upper-case).",
    )

    # --- YOLO ---------------------------------------------------------------
    yolo_model_path: str = Field(
        default=str(MODEL_DIR / "best.pt"),
        description="Path to the YOLO model weights.",
    )
    yolo_confidence: float = Field(
        default=0.25,
        description="Minimum confidence threshold for detections.",
    )

    # --- OCR ----------------------------------------------------------------
    ocr_languages: list[str] = Field(
        default=["en", "hi"],
        description="PaddleOCR language codes.",
    )
    ocr_lang: str = Field(
        default="en",
        description="Primary PaddleOCR language code.",
    )
    ocr_confidence: float = Field(
        default=0.5,
        description="Minimum confidence threshold for OCR text regions.",
    )

    # --- Pre-processing -----------------------------------------------------
    target_size: int = Field(
        default=640,
        description="Resize longest edge to this value (pixels).",
    )

    # --- Derived (computed at init) -----------------------------------------
    @property
    def max_upload_bytes(self) -> int:
        return self.max_upload_mb * 1024 * 1024

    model_config = {"env_prefix": "APKAVACH_", "env_file": ".env", "extra": "ignore"}


# Module-level singleton.
settings = Settings()

