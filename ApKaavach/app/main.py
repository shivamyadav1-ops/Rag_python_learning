"""FastAPI application entrypoint for AP KAVACH Image Analysis."""

from __future__ import annotations

from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse

from app.api.routes import router
from app.services.image_analysis_service import ImageAnalysisService


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Initialize YOLO and PaddleOCR once on startup."""
    app.state.analysis_service = ImageAnalysisService()
    yield


app = FastAPI(
    title="AP KAVACH — Image Analysis API",
    version="0.1.0",
    description="Object detection (YOLO11n) and OCR (PaddleOCR) with task routing.",
    lifespan=lifespan,
)


@app.exception_handler(HTTPException)
async def http_exception_handler(_request: Request, exc: HTTPException) -> JSONResponse:
    """Return structured ErrorResponse envelopes without leaking internals."""
    if isinstance(exc.detail, dict) and "error" in exc.detail:
        return JSONResponse(status_code=exc.status_code, content=exc.detail)
    return JSONResponse(
        status_code=exc.status_code,
        content={"error": {"code": "HTTP_ERROR", "message": str(exc.detail)}},
    )


app.include_router(router)
