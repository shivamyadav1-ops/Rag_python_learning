"""Result processing and merging stage combining YOLO detections and OCR output."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass

from app.ocr.text_processor import deduplicate_ocr_items, join_full_text
from app.schemas.response import AnalysisSummary, DetectionItem, OcrItem


@dataclass(frozen=True)
class MergedAnalysisResult:
    """Unified output of the result processing and merging stage."""

    detections: list[DetectionItem]
    ocr_results: list[OcrItem]
    full_text: str
    summary: AnalysisSummary


def _box_area(box: list[int]) -> int:
    return max(0, box[2] - box[0]) * max(0, box[3] - box[1])


def _intersection_over_ocr(det_box: list[int], ocr_box: list[int]) -> float:
    """Fraction of the OCR box area that lies inside the detection box."""
    ocr_area = _box_area(ocr_box)
    if ocr_area <= 0:
        return 0.0

    ix1 = max(det_box[0], ocr_box[0])
    iy1 = max(det_box[1], ocr_box[1])
    ix2 = min(det_box[2], ocr_box[2])
    iy2 = min(det_box[3], ocr_box[3])

    if ix2 <= ix1 or iy2 <= iy1:
        return 0.0

    inter = (ix2 - ix1) * (iy2 - iy1)
    return inter / ocr_area


class ResultMerger:
    """Processes, links, and merges object detection and OCR results."""

    def __init__(self, containment_threshold: float = 0.5) -> None:
        self.containment_threshold = containment_threshold

    def merge(
        self,
        detections: list[DetectionItem],
        ocr_results: list[OcrItem],
    ) -> MergedAnalysisResult:
        """Deduplicate OCR items, link them to containing objects, and summarize."""
        clean_ocr = deduplicate_ocr_items(ocr_results)

        # Clone detections so we don't mutate caller objects unexpectedly.
        merged_detections = [
            det.model_copy(update={"associated_texts": []}) for det in detections
        ]

        linked_count = 0
        for ocr in clean_ocr:
            # Find the most specific (smallest-area) detection box that contains this text.
            best_idx: int | None = None
            best_area: int | None = None

            for idx, det in enumerate(merged_detections):
                overlap = _intersection_over_ocr(det.bbox, ocr.bbox)
                if overlap >= self.containment_threshold:
                    area = _box_area(det.bbox)
                    if best_area is None or area < best_area:
                        best_area = area
                        best_idx = idx

            if best_idx is not None:
                merged_detections[best_idx].associated_texts.append(ocr.text)
                linked_count += 1

        counts = dict(Counter(det.label for det in merged_detections))
        summary = AnalysisSummary(
            total_objects=len(merged_detections),
            object_counts=counts,
            total_text_regions=len(clean_ocr),
            linked_text_count=linked_count,
        )

        return MergedAnalysisResult(
            detections=merged_detections,
            ocr_results=clean_ocr,
            full_text=join_full_text(clean_ocr),
            summary=summary,
        )
