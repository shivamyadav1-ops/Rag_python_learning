"""End-to-end image analysis orchestration service."""

from __future__ import annotations

import time

from app.core.config import Settings, settings
from app.object_detection.detector import YoloDetector
from app.object_detection.visualizer import draw_annotations
from app.ocr.engine import OcrEngine
from app.preprocessing.image_processor import preprocess_image, validate_image_bytes
from app.schemas.response import (
    DetectionItem,
    ImageAnalysisResponse,
    ImageMetadata,
    OcrItem,
    TaskMode,
)
from app.services.result_merger import ResultMerger
from app.services.task_router import TaskRouter
from app.storage.image_storage import ImageStorage


class ImageAnalysisService:
    """Coordinates validation, preprocessing, routing, detection, OCR, merging, and output."""

    def __init__(
        self,
        detector: YoloDetector | None = None,
        ocr_engine: OcrEngine | None = None,
        router: TaskRouter | None = None,
        merger: ResultMerger | None = None,
        storage: ImageStorage | None = None,
        cfg: Settings = settings,
    ) -> None:
        self.cfg = cfg
        self.detector = detector or YoloDetector(cfg=cfg)
        self.ocr_engine = ocr_engine or OcrEngine(cfg=cfg)
        self.router = router or TaskRouter()
        self.merger = merger or ResultMerger()
        self.storage = storage or ImageStorage()

    def analyze(
        self,
        raw_bytes: bytes,
        filename: str | None = None,
        mode: TaskMode = TaskMode.AUTO,
    ) -> ImageAnalysisResponse:
        """Run the complete analysis pipeline on uploaded image bytes."""
        start_time = time.perf_counter()

        # 1. Validate & decode uploaded image.
        validated = validate_image_bytes(raw_bytes, filename=filename, cfg=self.cfg)
        image_id = self.storage.generate_image_id()

        # 2. Preserve original upload.
        self.storage.save_original(image_id, raw_bytes, validated)

        # 3. Preprocess for inference.
        preprocessed = preprocess_image(validated, cfg=self.cfg)

        # 4. Task routing: run detection first when enabled, then route to OCR.
        detections: list[DetectionItem] = []
        if self.router.should_run_detection(mode):
            detections = self.detector.detect(preprocessed)

        routing = self.router.route(preprocessed, mode=mode, detections=detections)

        ocr_results: list[OcrItem] = []
        if routing.run_ocr:
            ocr_results = self.ocr_engine.recognize(
                validated=validated,
                preprocessed=preprocessed,
                detections=detections,
                use_crops=routing.use_ocr_crops,
                target_labels=routing.ocr_target_labels,
            )

        # 5. Result processing & merging stage (detected objects + extracted text).
        merged = self.merger.merge(detections=detections, ocr_results=ocr_results)

        # 6. Final visual annotations (separate from inference).
        annotated = draw_annotations(
            validated.bgr_image,
            merged.detections,
            merged.ocr_results,
        )
        self.storage.save_annotated(image_id, annotated)

        elapsed_ms = round((time.perf_counter() - start_time) * 1000.0, 2)

        response = ImageAnalysisResponse(
            image_id=image_id,
            metadata=ImageMetadata(
                image_id=image_id,
                filename=validated.filename,
                image_format=validated.image_format,
                width=validated.width,
                height=validated.height,
                size_bytes=validated.size_bytes,
            ),
            routing=routing,
            detections=merged.detections,
            ocr_results=merged.ocr_results,
            full_text=merged.full_text,
            summary=merged.summary,
            annotated_image_url=f"/api/v1/images/{image_id}/annotated",
            processing_time_ms=elapsed_ms,
        )

        # 7. Persist analysis JSON.
        self.storage.save_json(image_id, response)
        return response
