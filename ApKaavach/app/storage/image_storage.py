"""Persist original images, annotated outputs, and analysis JSON by image_id."""

from __future__ import annotations

from pathlib import Path
import uuid

import cv2
import numpy as np

from app.core.config import OUTPUT_DIR, UPLOAD_DIR
from app.preprocessing.image_processor import ValidatedImage
from app.schemas.response import ImageAnalysisResponse

EXTENSION_FOR_FORMAT: dict[str, str] = {
    "JPEG": ".jpg",
    "PNG": ".png",
    "WEBP": ".webp",
}


class ImageStorage:
    """Manages filesystem persistence for original, annotated, and JSON artifacts."""

    def __init__(
        self,
        upload_dir: Path = UPLOAD_DIR,
        output_dir: Path = OUTPUT_DIR,
    ) -> None:
        self.upload_dir = upload_dir
        self.annotated_dir = output_dir / "annotated"
        self.json_dir = output_dir / "json"

        self.upload_dir.mkdir(parents=True, exist_ok=True)
        self.annotated_dir.mkdir(parents=True, exist_ok=True)
        self.json_dir.mkdir(parents=True, exist_ok=True)

    @staticmethod
    def generate_image_id() -> str:
        """Generate a unique identifier for each uploaded image."""
        return uuid.uuid4().hex[:12]

    def save_original(
        self,
        image_id: str,
        raw_bytes: bytes,
        validated: ValidatedImage,
    ) -> Path:
        """Save the untouched uploaded bytes without overwriting."""
        ext = Path(validated.filename).suffix.lower()
        if not ext:
            ext = EXTENSION_FOR_FORMAT.get(validated.image_format, ".jpg")
        target = self.upload_dir / f"{image_id}_original{ext}"
        target.write_bytes(raw_bytes)
        return target

    def save_annotated(self, image_id: str, annotated_bgr: np.ndarray) -> Path:
        """Save the rendered annotated image as PNG."""
        target = self.annotated_dir / f"{image_id}_annotated.png"
        cv2.imwrite(str(target), annotated_bgr)
        return target

    def save_json(self, image_id: str, response: ImageAnalysisResponse) -> Path:
        """Persist the structured analysis JSON alongside the image_id."""
        target = self.json_dir / f"{image_id}.json"
        target.write_text(response.model_dump_json(indent=2), encoding="utf-8")
        return target

    def get_annotated_path(self, image_id: str) -> Path | None:
        """Return the annotated image path if it exists."""
        candidate = self.annotated_dir / f"{image_id}_annotated.png"
        return candidate if candidate.exists() else None
