"""Tests for task routing, text processing, detector, visualizer, and FastAPI routes."""

from __future__ import annotations

from io import BytesIO
from pathlib import Path
from unittest.mock import MagicMock

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from app.core.config import Settings
from app.main import app
from app.object_detection.detector import YoloDetector
from app.object_detection.visualizer import draw_annotations
from app.ocr.text_processor import (
    deduplicate_ocr_items,
    join_full_text,
    normalize_ocr_text,
)
from app.preprocessing.image_processor import preprocess_image, validate_image_bytes
from app.schemas.response import DetectionItem, OcrItem, TaskMode
from app.services.image_analysis_service import ImageAnalysisService
from app.services.result_merger import ResultMerger
from app.services.task_router import TaskRouter
from app.storage.image_storage import ImageStorage


def _make_sample_jpeg(width: int = 800, height: int = 600) -> bytes:
    img = Image.new("RGB", (width, height), (240, 240, 240))
    buf = BytesIO()
    img.save(buf, format="JPEG")
    return buf.getvalue()


class TestTaskRouter:
    def _preprocessed(self):
        cfg = Settings(target_size=640)
        validated = validate_image_bytes(_make_sample_jpeg(800, 600), "sample.jpg", cfg)
        return preprocess_image(validated, cfg)

    def test_detection_only_mode(self):
        router = TaskRouter()
        decision = router.route(self._preprocessed(), mode=TaskMode.DETECTION_ONLY)
        assert decision.run_detection is True
        assert decision.run_ocr is False
        assert decision.use_ocr_crops is False

    def test_ocr_only_mode(self):
        router = TaskRouter()
        assert router.should_run_detection(TaskMode.OCR_ONLY) is False
        decision = router.route(self._preprocessed(), mode=TaskMode.OCR_ONLY)
        assert decision.run_detection is False
        assert decision.run_ocr is True

    def test_auto_mode_enables_crops_for_number_plate(self):
        router = TaskRouter()
        dets = [DetectionItem(class_id=0, label="number_plate", confidence=0.82, bbox=[10, 20, 110, 60])]
        decision = router.route(self._preprocessed(), mode=TaskMode.AUTO, detections=dets)
        assert decision.run_detection is True
        assert decision.run_ocr is True
        assert decision.use_ocr_crops is True
        assert "number_plate" in decision.ocr_target_labels

    def test_auto_mode_enables_crops_for_vehicles(self):
        router = TaskRouter()
        dets = [DetectionItem(class_id=2, label="car", confidence=0.91, bbox=[50, 50, 300, 250])]
        decision = router.route(self._preprocessed(), mode=TaskMode.AUTO, detections=dets)
        assert decision.run_ocr is True
        assert decision.use_ocr_crops is True
        assert "car" in decision.ocr_target_labels

    def test_auto_mode_falls_back_to_full_ocr_when_no_detections(self):
        router = TaskRouter()
        decision = router.route(self._preprocessed(), mode=TaskMode.AUTO, detections=[])
        assert decision.run_detection is True
        assert decision.run_ocr is True
        assert decision.use_ocr_crops is False


class TestTextProcessor:
    def test_normalize_ocr_text_collapses_whitespace(self):
        assert normalize_ocr_text("  AP   09\nAB   1234  ") == "AP 09 AB 1234"

    def test_deduplicate_ocr_items_merges_overlapping_duplicates(self):
        items = [
            OcrItem(
                text="AP 09 AB 1234",
                normalized_text="AP 09 AB 1234",
                confidence=0.95,
                bbox=[100, 100, 250, 140],
                source="crop:number_plate",
            ),
            OcrItem(
                text="AP 09 AB 1234",
                normalized_text="AP 09 AB 1234",
                confidence=0.72,
                bbox=[102, 101, 248, 139],
                source="full_image",
            ),
        ]
        deduped = deduplicate_ocr_items(items)
        assert len(deduped) == 1
        assert deduped[0].confidence == 0.95

    def test_join_full_text(self):
        items = [
            OcrItem(text="Line 1", normalized_text="Line 1", confidence=0.9, bbox=[0, 0, 50, 20]),
            OcrItem(text="Line 2", normalized_text="Line 2", confidence=0.9, bbox=[0, 30, 50, 50]),
        ]
        assert join_full_text(items) == "Line 1\nLine 2"


class TestVisualizer:
    def test_draw_annotations_preserves_shape(self):
        img = np.zeros((200, 300, 3), dtype=np.uint8)
        dets = [DetectionItem(class_id=2, label="car", confidence=0.9, bbox=[10, 20, 150, 120])]
        ocrs = [OcrItem(text="AP09AB1234", normalized_text="AP09AB1234", confidence=0.88, bbox=[40, 80, 120, 110])]
        annotated = draw_annotations(img, dets, ocrs)
        assert annotated.shape == img.shape
        assert not np.array_equal(annotated, img)


class TestYoloDetectorIntegration:
    def test_real_yolo_model_runs_and_scales_boxes(self):
        cfg = Settings()
        if not Path(cfg.yolo_model_path).exists():
            pytest.skip("YOLO weights not present")

        detector = YoloDetector(cfg=cfg)
        assert detector.is_loaded is True

        # Run on a real test image from dataset if available, else synthetic.
        sample_path = Path("datasets/yolo_dataset/images/vp_zenitsu_0025.jpg")
        raw = sample_path.read_bytes() if sample_path.exists() else _make_sample_jpeg(800, 600)
        validated = validate_image_bytes(raw, "test.jpg", cfg)
        preprocessed = preprocess_image(validated, cfg)

        detections = detector.detect(preprocessed)
        for det in detections:
            x1, y1, x2, y2 = det.bbox
            assert 0 <= x1 < x2 <= validated.width
            assert 0 <= y1 < y2 <= validated.height


class TestApiRoutes:
    def test_health_and_analyze_with_mocked_models(self, tmp_path: Path):
        mock_detector = MagicMock()
        mock_detector.is_loaded = True
        mock_detector.detect.return_value = [
            DetectionItem(class_id=0, label="number_plate", confidence=0.87, bbox=[100, 120, 300, 180])
        ]

        mock_ocr = MagicMock()
        mock_ocr.is_loaded = True
        mock_ocr.recognize.return_value = [
            OcrItem(
                text="AP 09 AB 1234",
                normalized_text="AP 09 AB 1234",
                confidence=0.96,
                bbox=[105, 125, 295, 175],
                source="crop:number_plate",
            )
        ]

        storage = ImageStorage(
            upload_dir=tmp_path / "uploads",
            output_dir=tmp_path / "outputs",
        )
        service = ImageAnalysisService(
            detector=mock_detector,
            ocr_engine=mock_ocr,
            router=TaskRouter(),
            storage=storage,
        )
        app.state.analysis_service = service

        client = TestClient(app, raise_server_exceptions=False)

        # 1. Health endpoint
        health = client.get("/health")
        assert health.status_code == 200
        assert health.json() == {"status": "ok", "yolo_loaded": True, "ocr_loaded": True}

        # 2. Analyze endpoint
        res = client.post(
            "/api/v1/images/analyze",
            files={"file": ("plate.jpg", _make_sample_jpeg(640, 480), "image/jpeg")},
            data={"mode": "auto"},
        )
        assert res.status_code == 200
        body = res.json()
        assert body["routing"]["run_detection"] is True
        assert body["routing"]["run_ocr"] is True
        assert body["routing"]["use_ocr_crops"] is True
        assert body["full_text"] == "AP 09 AB 1234"
        assert len(body["detections"]) == 1
        assert body["detections"][0]["associated_texts"] == ["AP 09 AB 1234"]
        assert body["summary"]["total_objects"] == 1
        assert body["summary"]["linked_text_count"] == 1

        # 3. Annotated image endpoint
        ann_res = client.get(body["annotated_image_url"])
        assert ann_res.status_code == 200
        assert ann_res.headers["content-type"] == "image/png"

        # 4. Invalid file returns structured error without stack trace
        bad_res = client.post(
            "/api/v1/images/analyze",
            files={"file": ("bad.txt", b"not an image", "text/plain")},
        )
        assert bad_res.status_code == 415
        assert "error" in bad_res.json()


class TestResultMerger:
    def test_links_text_to_most_specific_containing_object(self):
        car = DetectionItem(class_id=2, label="car", confidence=0.92, bbox=[0, 0, 500, 400])
        plate = DetectionItem(class_id=0, label="number_plate", confidence=0.85, bbox=[100, 200, 260, 250])
        plate_text = OcrItem(
            text="AP 09 AB 1234",
            normalized_text="AP 09 AB 1234",
            confidence=0.95,
            bbox=[110, 210, 250, 240],
        )
        outside_text = OcrItem(
            text="HIGHWAY EXIT",
            normalized_text="HIGHWAY EXIT",
            confidence=0.88,
            bbox=[550, 20, 700, 60],
        )

        merged = ResultMerger().merge([car, plate], [plate_text, outside_text])
        # Plate gets the text (smaller containing box), not car.
        assert merged.detections[0].associated_texts == []
        assert merged.detections[1].associated_texts == ["AP 09 AB 1234"]
        assert merged.summary.total_objects == 2
        assert merged.summary.object_counts == {"car": 1, "number_plate": 1}
        assert merged.summary.total_text_regions == 2
        assert merged.summary.linked_text_count == 1
