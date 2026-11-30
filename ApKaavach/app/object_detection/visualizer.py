"""Annotation rendering for object detections and OCR text regions."""

from __future__ import annotations

import cv2
import numpy as np

from app.schemas.response import DetectionItem, OcrItem

# Distinct BGR colors so object detections and OCR regions are easy to tell apart.
DETECTION_COLOR = (40, 180, 60)   # Green
OCR_COLOR = (220, 120, 20)        # Blue
TEXT_BG_DARK = (25, 25, 25)
WHITE = (255, 255, 255)


def _draw_label(
    canvas: np.ndarray,
    text: str,
    anchor_x: int,
    anchor_y: int,
    bg_color: tuple[int, int, int],
    above: bool = True,
) -> None:
    """Draw a readable text badge near a bounding box."""
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 0.5
    thickness = 1

    (text_w, text_h), baseline = cv2.getTextSize(text, font, font_scale, thickness)
    pad = 4

    if above:
        y2 = max(text_h + pad * 2, anchor_y)
        y1 = y2 - text_h - pad * 2
    else:
        y1 = min(canvas.shape[0] - text_h - pad * 2, anchor_y)
        y2 = y1 + text_h + pad * 2

    x1 = max(0, min(canvas.shape[1] - text_w - pad * 2, anchor_x))
    x2 = x1 + text_w + pad * 2

    cv2.rectangle(canvas, (x1, y1), (x2, y2), bg_color, thickness=-1)
    cv2.putText(
        canvas,
        text,
        (x1 + pad, y2 - pad - baseline // 2),
        font,
        font_scale,
        WHITE,
        thickness,
        cv2.LINE_AA,
    )


def _draw_dashed_rectangle(
    canvas: np.ndarray,
    pt1: tuple[int, int],
    pt2: tuple[int, int],
    color: tuple[int, int, int],
    thickness: int = 2,
    dash_length: int = 8,
) -> None:
    """Draw a dashed rectangle to visually distinguish OCR regions from detections."""
    x1, y1 = pt1
    x2, y2 = pt2
    edges = [
        ((x1, y1), (x2, y1)),
        ((x2, y1), (x2, y2)),
        ((x2, y2), (x1, y2)),
        ((x1, y2), (x1, y1)),
    ]
    for start, end in edges:
        dist = int(np.hypot(end[0] - start[0], end[1] - start[1]))
        if dist == 0:
            continue
        for i in range(0, dist, dash_length * 2):
            t1 = i / dist
            t2 = min(1.0, (i + dash_length) / dist)
            p1 = (
                int(round(start[0] + (end[0] - start[0]) * t1)),
                int(round(start[1] + (end[1] - start[1]) * t1)),
            )
            p2 = (
                int(round(start[0] + (end[0] - start[0]) * t2)),
                int(round(start[1] + (end[1] - start[1]) * t2)),
            )
            cv2.line(canvas, p1, p2, color, thickness, cv2.LINE_AA)


def draw_annotations(
    bgr_image: np.ndarray,
    detections: list[DetectionItem],
    ocr_results: list[OcrItem],
    show_confidence: bool = True,
) -> np.ndarray:
    """Render object detections and OCR regions onto a copy of the original image."""
    annotated = bgr_image.copy()

    # 1. Object detections: solid green boxes with top label badges.
    for det in detections:
        x1, y1, x2, y2 = det.bbox
        cv2.rectangle(annotated, (x1, y1), (x2, y2), DETECTION_COLOR, thickness=2)
        label = (
            f"{det.label} {det.confidence:.2f}"
            if show_confidence
            else det.label
        )
        _draw_label(annotated, label, x1, y1, DETECTION_COLOR, above=True)

    # 2. OCR regions: dashed blue boxes with bottom text badges.
    for ocr in ocr_results:
        x1, y1, x2, y2 = ocr.bbox
        _draw_dashed_rectangle(annotated, (x1, y1), (x2, y2), OCR_COLOR, thickness=2)
        preview = ocr.text if len(ocr.text) <= 28 else f"{ocr.text[:25]}..."
        label = f"{preview} ({ocr.confidence:.2f})" if show_confidence else preview
        _draw_label(annotated, label, x1, y2, OCR_COLOR, above=False)

    return annotated
