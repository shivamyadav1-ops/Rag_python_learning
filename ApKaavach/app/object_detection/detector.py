"""Ultralytics YOLO object detection wrapper."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from ultralytics import YOLO

from app.core.config import Settings, settings
from app.preprocessing.image_processor import PreprocessedImage
from app.schemas.response import DetectionItem


class YoloDetector:
    """Loads a YOLO model once and runs inference on preprocessed images."""

    def __init__(
        self,
        model_path: str | Path | None = None,
        confidence: float | None = None,
        device: str = "cpu",
        cfg: Settings = settings,
    ) -> None:
        self.model_path = str(model_path or cfg.yolo_model_path)
        self.confidence = confidence if confidence is not None else cfg.yolo_confidence
        self.device = device
        self._model: Any = YOLO(self.model_path)

    @property
    def is_loaded(self) -> bool:
        return self._model is not None

    @property
    def class_names(self) -> dict[int, str]:
        return getattr(self._model, "names", {})

    def detect(
        self,
        preprocessed: PreprocessedImage,
        confidence: float | None = None,
    ) -> list[DetectionItem]:
        """Run YOLO inference and map boxes back to original image pixels."""
        conf_threshold = confidence if confidence is not None else self.confidence

        results = self._model(
            preprocessed.bgr_resized,
            conf=conf_threshold,
            device=self.device,
            verbose=False,
        )

        if not results:
            return []

        result = results[0]
        boxes = result.boxes
        if boxes is None or len(boxes) == 0:
            return []

        names = result.names or self.class_names
        orig_w = preprocessed.original_width
        orig_h = preprocessed.original_height
        scale_x = preprocessed.scale_x
        scale_y = preprocessed.scale_y

        detections: list[DetectionItem] = []
        for box in boxes:
            cls_id = int(box.cls[0].item())
            conf_score = float(box.conf[0].item())
            x1, y1, x2, y2 = box.xyxy[0].tolist()

            # Map resized coordinates back to original pixel space and clamp.
            x_min = max(0, min(orig_w, int(round(x1 * scale_x))))
            y_min = max(0, min(orig_h, int(round(y1 * scale_y))))
            x_max = max(0, min(orig_w, int(round(x2 * scale_x))))
            y_max = max(0, min(orig_h, int(round(y2 * scale_y))))

            if x_max <= x_min or y_max <= y_min:
                continue

            label = str(names.get(cls_id, f"class_{cls_id}"))
            detections.append(
                DetectionItem(
                    class_id=cls_id,
                    label=label,
                    confidence=round(conf_score, 4),
                    bbox=[x_min, y_min, x_max, y_max],
                )
            )

        # Sort highest confidence first for deterministic output.
        detections.sort(key=lambda item: item.confidence, reverse=True)
        return detections
