"""Pydantic response schemas for the AP KAVACH Image Analysis API."""

from __future__ import annotations

from enum import Enum
from typing import Literal

from pydantic import BaseModel, Field


class TaskMode(str, Enum):
    """Supported pipeline routing modes."""

    AUTO = "auto"
    BOTH = "both"
    DETECTION_ONLY = "detection_only"
    OCR_ONLY = "ocr_only"


class BoundingBox(BaseModel):
    """Pixel-space bounding box in the original image: [x_min, y_min, x_max, y_max]."""

    x_min: int
    y_min: int
    x_max: int
    y_max: int


class DetectionItem(BaseModel):
    """Single object detection result."""

    class_id: int
    label: str
    confidence: float = Field(ge=0.0, le=1.0)
    bbox: list[int] = Field(
        min_length=4,
        max_length=4,
        description="[x_min, y_min, x_max, y_max] in original image pixels.",
    )
    associated_texts: list[str] = Field(
        default_factory=list,
        description="OCR texts spatially matched inside this object's bounding box.",
    )


class OcrItem(BaseModel):
    """Single OCR text recognition result."""

    text: str
    normalized_text: str
    confidence: float = Field(ge=0.0, le=1.0)
    bbox: list[int] = Field(
        min_length=4,
        max_length=4,
        description="[x_min, y_min, x_max, y_max] in original image pixels.",
    )
    source: str = Field(
        default="full_image",
        description="Origin of the OCR pass (e.g. 'full_image', 'crop:number_plate', 'variant:clahe').",
    )


class RoutingDecision(BaseModel):
    """Describes how the task router dispatched the preprocessed image."""

    requested_mode: TaskMode
    run_detection: bool
    run_ocr: bool
    use_ocr_crops: bool = False
    ocr_target_labels: list[str] = Field(default_factory=list)
    reason: str


class ImageMetadata(BaseModel):
    """Metadata for an uploaded and validated image."""

    image_id: str
    filename: str
    image_format: str
    width: int
    height: int
    size_bytes: int


class AnalysisSummary(BaseModel):
    """Aggregated counts produced by the result processing and merging stage."""

    total_objects: int = 0
    object_counts: dict[str, int] = Field(default_factory=dict)
    total_text_regions: int = 0
    linked_text_count: int = 0


class ImageAnalysisResponse(BaseModel):
    """Top-level response returned by POST /api/v1/images/analyze."""

    image_id: str
    metadata: ImageMetadata
    routing: RoutingDecision
    detections: list[DetectionItem] = Field(default_factory=list)
    ocr_results: list[OcrItem] = Field(default_factory=list)
    full_text: str = ""
    summary: AnalysisSummary = Field(default_factory=AnalysisSummary)
    annotated_image_url: str | None = None
    processing_time_ms: float


class HealthResponse(BaseModel):
    """Health check response."""

    status: Literal["ok", "degraded"] = "ok"
    yolo_loaded: bool = False
    ocr_loaded: bool = False


class ErrorDetail(BaseModel):
    """Structured error payload."""

    code: str
    message: str


class ErrorResponse(BaseModel):
    """Standard error envelope."""

    error: ErrorDetail
