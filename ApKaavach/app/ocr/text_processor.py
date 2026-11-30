"""OCR text normalization and deduplication helpers."""

from __future__ import annotations

import re

from app.schemas.response import OcrItem


def normalize_ocr_text(raw_text: str) -> str:
    """Return a search-friendly normalized string without altering raw text.

    Collapses repeated whitespace, strips leading/trailing punctuation noise,
    and normalizes unicode spaces.
    """
    if not raw_text:
        return ""
    collapsed = re.sub(r"\s+", " ", raw_text).strip()
    return collapsed


def _bbox_iou(box_a: list[int], box_b: list[int]) -> float:
    """Compute Intersection-over-Union for two [x_min, y_min, x_max, y_max] boxes."""
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b

    inter_x1 = max(ax1, bx1)
    inter_y1 = max(ay1, by1)
    inter_x2 = min(ax2, bx2)
    inter_y2 = min(ay2, by2)

    if inter_x2 <= inter_x1 or inter_y2 <= inter_y1:
        return 0.0

    inter_area = (inter_x2 - inter_x1) * (inter_y2 - inter_y1)
    area_a = max(1, (ax2 - ax1) * (ay2 - ay1))
    area_b = max(1, (bx2 - bx1) * (by2 - by1))
    return inter_area / (area_a + area_b - inter_area)


def deduplicate_ocr_items(
    items: list[OcrItem],
    iou_threshold: float = 0.5,
) -> list[OcrItem]:
    """Merge overlapping OCR detections from full-image and crop/variant passes.

    Keeps the higher-confidence recognition when two boxes overlap heavily and
    produce similar normalized text.
    """
    if not items:
        return []

    ordered = sorted(items, key=lambda x: x.confidence, reverse=True)
    kept: list[OcrItem] = []

    for candidate in ordered:
        duplicate = False
        for existing in kept:
            if _bbox_iou(candidate.bbox, existing.bbox) >= iou_threshold:
                if (
                    candidate.normalized_text.lower() == existing.normalized_text.lower()
                    or candidate.normalized_text.lower() in existing.normalized_text.lower()
                ):
                    duplicate = True
                    break
        if not duplicate:
            kept.append(candidate)

    # Sort top-to-bottom, left-to-right for natural reading order.
    kept.sort(key=lambda item: (item.bbox[1], item.bbox[0]))
    return kept


def join_full_text(items: list[OcrItem]) -> str:
    """Join OCR items in reading order into a single text block."""
    return "\n".join(item.text for item in items if item.text.strip())
