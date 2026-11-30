"""Task router that dispatches preprocessed images to YOLO and/or OCR."""

from __future__ import annotations

from app.preprocessing.image_processor import PreprocessedImage
from app.schemas.response import DetectionItem, RoutingDecision, TaskMode

# Object classes that directly contain or indicate readable text.
TEXT_BEARING_CLASSES: set[str] = {
    "number_plate",
    "document",
    "signboard",
    "book",
    "cell_phone",
    "laptop",
    "tv",
}

# Vehicle classes that may contain a number plate even if the plate box was missed.
VEHICLE_CLASSES: set[str] = {
    "car",
    "motorcycle",
    "bus",
    "truck",
}

# Classes whose bounding-box crops are worth passing to OCR for sharper reads.
OCR_CROP_PRIORITY_CLASSES: set[str] = {"number_plate", "signboard", "document"} | VEHICLE_CLASSES


class TaskRouter:
    """Routes preprocessed images between YOLO object detection and PaddleOCR."""

    def should_run_detection(self, mode: TaskMode) -> bool:
        """Return True if YOLO object detection should run before/during routing."""
        return mode in (TaskMode.AUTO, TaskMode.BOTH, TaskMode.DETECTION_ONLY)

    def route(
        self,
        preprocessed: PreprocessedImage,
        mode: TaskMode = TaskMode.AUTO,
        detections: list[DetectionItem] | None = None,
    ) -> RoutingDecision:
        """Decide which pipelines (YOLO / OCR / OCR crops) should execute."""
        detections = detections or []

        if mode == TaskMode.DETECTION_ONLY:
            return RoutingDecision(
                requested_mode=mode,
                run_detection=True,
                run_ocr=False,
                use_ocr_crops=False,
                ocr_target_labels=[],
                reason="Explicit detection_only mode requested.",
            )

        if mode == TaskMode.OCR_ONLY:
            return RoutingDecision(
                requested_mode=mode,
                run_detection=False,
                run_ocr=True,
                use_ocr_crops=False,
                ocr_target_labels=[],
                reason="Explicit ocr_only mode requested.",
            )

        detected_labels = {det.label for det in detections}
        crop_labels = sorted(detected_labels & OCR_CROP_PRIORITY_CLASSES)
        text_labels = sorted(detected_labels & TEXT_BEARING_CLASSES)

        if mode == TaskMode.BOTH:
            return RoutingDecision(
                requested_mode=mode,
                run_detection=True,
                run_ocr=True,
                use_ocr_crops=bool(crop_labels),
                ocr_target_labels=crop_labels,
                reason=(
                    f"Explicit both mode; OCR will run on full image"
                    f"{' and priority crops: ' + ', '.join(crop_labels) if crop_labels else ''}."
                ),
            )

        # TaskMode.AUTO:
        # Always run detection first, then route to OCR with crop awareness:
        # - If text-bearing objects or vehicles are found, enable targeted OCR crops.
        # - Even when no objects are detected, run full-image OCR so text-only
        #   scenes (documents, signs, screenshots) are never missed.
        if text_labels:
            reason = (
                f"Detected text-bearing objects ({', '.join(text_labels)}); "
                "routing to full-image + targeted-crop OCR."
            )
        elif crop_labels:
            reason = (
                f"Detected vehicles ({', '.join(crop_labels)}); "
                "routing to full-image + vehicle-crop OCR for plates/markings."
            )
        else:
            reason = (
                f"Image ({preprocessed.original_width}x{preprocessed.original_height}) "
                "routed to both YOLO and full-image OCR fallback."
            )

        return RoutingDecision(
            requested_mode=mode,
            run_detection=True,
            run_ocr=True,
            use_ocr_crops=bool(crop_labels),
            ocr_target_labels=crop_labels,
            reason=reason,
        )
