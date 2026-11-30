"""HTTP endpoints for the AP KAVACH Image Analysis API."""

from __future__ import annotations

from fastapi import APIRouter, Depends, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse

from app.preprocessing.image_processor import ImageValidationError
from app.schemas.response import (
    ErrorDetail,
    ErrorResponse,
    HealthResponse,
    ImageAnalysisResponse,
    TaskMode,
)
from app.services.image_analysis_service import ImageAnalysisService

router = APIRouter()


def get_analysis_service(request: Request) -> ImageAnalysisService:
    """Retrieve the singleton ImageAnalysisService stored on app.state."""
    service = getattr(request.app.state, "analysis_service", None)
    if service is None:
        raise HTTPException(status_code=503, detail="Analysis service is not initialized.")
    return service


@router.get("/health", response_model=HealthResponse, tags=["Health"])
def health_check(request: Request) -> HealthResponse:
    """Report readiness of the API and loaded ML models."""
    service: ImageAnalysisService | None = getattr(
        request.app.state, "analysis_service", None
    )
    if service is None:
        return HealthResponse(status="degraded", yolo_loaded=False, ocr_loaded=False)

    yolo_ok = service.detector.is_loaded
    ocr_ok = service.ocr_engine.is_loaded
    return HealthResponse(
        status="ok" if (yolo_ok and ocr_ok) else "degraded",
        yolo_loaded=yolo_ok,
        ocr_loaded=ocr_ok,
    )


@router.post(
    "/api/v1/images/analyze",
    response_model=ImageAnalysisResponse,
    responses={
        400: {"model": ErrorResponse},
        413: {"model": ErrorResponse},
        415: {"model": ErrorResponse},
    },
    tags=["Image Analysis"],
)
async def analyze_image(
    file: UploadFile = File(..., description="Image file (JPG, PNG, or WEBP)."),
    mode: TaskMode = Form(
        default=TaskMode.AUTO,
        description="Task routing mode: auto, both, detection_only, or ocr_only.",
    ),
    service: ImageAnalysisService = Depends(get_analysis_service),
) -> ImageAnalysisResponse:
    """Validate, preprocess, route, and analyze an uploaded image."""
    raw_bytes = await file.read()
    try:
        return service.analyze(raw_bytes=raw_bytes, filename=file.filename, mode=mode)
    except ImageValidationError as exc:
        status_map = {
            "FILE_TOO_LARGE": 413,
            "IMAGE_TOO_LARGE": 413,
            "INVALID_FILE_TYPE": 415,
        }
        status_code = status_map.get(exc.code, 400)
        raise HTTPException(
            status_code=status_code,
            detail=ErrorResponse(
                error=ErrorDetail(code=exc.code, message=exc.message)
            ).model_dump(),
        ) from exc


@router.get("/api/v1/images/{image_id}/annotated", tags=["Image Analysis"])
def get_annotated_image(
    image_id: str,
    service: ImageAnalysisService = Depends(get_analysis_service),
) -> FileResponse:
    """Serve the annotated PNG image for a previously analyzed upload."""
    # Prevent path traversal via image_id.
    if not image_id.isalnum():
        raise HTTPException(status_code=400, detail="Invalid image_id.")

    path = service.storage.get_annotated_path(image_id)
    if path is None:
        raise HTTPException(status_code=404, detail="Annotated image not found.")
    return FileResponse(path, media_type="image/png")
