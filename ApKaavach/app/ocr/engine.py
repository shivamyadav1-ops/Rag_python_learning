"""PaddleOCR engine wrapper with crop-aware recognition."""

from __future__ import annotations

import os
from typing import Any

import cv2
import numpy as np

from app.core.config import Settings, settings
from app.ocr.text_processor import deduplicate_ocr_items, normalize_ocr_text
from app.preprocessing.image_processor import PreprocessedImage, ValidatedImage
from app.schemas.response import DetectionItem, OcrItem

# Avoid slow startup hoster checks once models are cached locally.
os.environ.setdefault("PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK", "True")


class OcrEngine:
    """Loads PaddleOCR once and runs text detection + recognition."""

    def __init__(
        self,
        lang: str | None = None,
        confidence: float | None = None,
        cfg: Settings = settings,
    ) -> None:
        from paddleocr import PaddleOCR

        self.lang = lang or cfg.ocr_lang
        self.confidence = confidence if confidence is not None else cfg.ocr_confidence
        self._ocr: Any = PaddleOCR(
            lang=self.lang,
            use_doc_orientation_classify=False,
            use_doc_unwarping=False,
            use_textline_orientation=False,
            enable_mkldnn=False,
        )

    @property
    def is_loaded(self) -> bool:
        return self._ocr is not None

    def _run_on_image(
        self,
        bgr_image: np.ndarray,
        scale_x: float = 1.0,
        scale_y: float = 1.0,
        offset_x: int = 0,
        offset_y: int = 0,
        max_w: int | None = None,
        max_h: int | None = None,
        source: str = "full_image",
        min_conf: float = 0.5,
    ) -> list[OcrItem]:
        """Run PaddleOCR on a single BGR image and map coordinates to original space."""
        if bgr_image.size == 0:
            return []

        raw_results = list(self._ocr.predict(bgr_image))
        if not raw_results:
            return []

        page = raw_results[0]
        texts = page.get("rec_texts") or []
        scores = page.get("rec_scores") or []
        boxes = page.get("rec_boxes")
        polys = page.get("dt_polys")

        items: list[OcrItem] = []
        for idx, raw_text in enumerate(texts):
            text_str = str(raw_text)
            if not text_str.strip():
                continue

            score = float(scores[idx]) if idx < len(scores) else 0.0
            if score < min_conf:
                continue

            if boxes is not None and idx < len(boxes):
                x1, y1, x2, y2 = [float(v) for v in boxes[idx]]
            elif polys is not None and idx < len(polys):
                poly = np.asarray(polys[idx])
                x1, y1 = float(poly[:, 0].min()), float(poly[:, 1].min())
                x2, y2 = float(poly[:, 0].max()), float(poly[:, 1].max())
            else:
                continue

            orig_x1 = int(round(x1 * scale_x)) + offset_x
            orig_y1 = int(round(y1 * scale_y)) + offset_y
            orig_x2 = int(round(x2 * scale_x)) + offset_x
            orig_y2 = int(round(y2 * scale_y)) + offset_y

            if max_w is not None:
                orig_x1 = max(0, min(max_w, orig_x1))
                orig_x2 = max(0, min(max_w, orig_x2))
            if max_h is not None:
                orig_y1 = max(0, min(max_h, orig_y1))
                orig_y2 = max(0, min(max_h, orig_y2))

            if orig_x2 <= orig_x1 or orig_y2 <= orig_y1:
                continue

            items.append(
                OcrItem(
                    text=text_str,
                    normalized_text=normalize_ocr_text(text_str),
                    confidence=round(score, 4),
                    bbox=[orig_x1, orig_y1, orig_x2, orig_y2],
                    source=source,
                )
            )

        return items

    def recognize(
        self,
        validated: ValidatedImage,
        preprocessed: PreprocessedImage,
        detections: list[DetectionItem] | None = None,
        use_crops: bool = False,
        target_labels: list[str] | None = None,
        confidence: float | None = None,
    ) -> list[OcrItem]:
        """Run OCR on the full image, priority crops, and CLAHE fallback if needed."""
        min_conf = confidence if confidence is not None else self.confidence
        orig_w, orig_h = validated.width, validated.height

        # 1. Primary pass on resized BGR image.
        all_items = self._run_on_image(
            preprocessed.bgr_resized,
            scale_x=preprocessed.scale_x,
            scale_y=preprocessed.scale_y,
            max_w=orig_w,
            max_h=orig_h,
            source="full_image",
            min_conf=min_conf,
        )

        # 2. Targeted high-res crops from original image for priority detections.
        if use_crops and detections and target_labels:
            label_set = set(target_labels)
            for det in detections:
                if det.label not in label_set:
                    continue
                x1, y1, x2, y2 = det.bbox
                crop = validated.bgr_image[y1:y2, x1:x2]
                if crop.size == 0 or crop.shape[0] < 12 or crop.shape[1] < 12:
                    continue
                crop_items = self._run_on_image(
                    crop,
                    offset_x=x1,
                    offset_y=y1,
                    max_w=orig_w,
                    max_h=orig_h,
                    source=f"crop:{det.label}",
                    min_conf=min_conf,
                )
                all_items.extend(crop_items)

        # 3. CLAHE variant fallback when nothing was recognized yet.
        if not all_items and preprocessed.ocr_variants:
            clahe_bgr = cv2.cvtColor(preprocessed.ocr_variants[0], cv2.COLOR_GRAY2BGR)
            all_items.extend(
                self._run_on_image(
                    clahe_bgr,
                    scale_x=preprocessed.scale_x,
                    scale_y=preprocessed.scale_y,
                    max_w=orig_w,
                    max_h=orig_h,
                    source="variant:clahe",
                    min_conf=min_conf,
                )
            )

        return deduplicate_ocr_items(all_items)
