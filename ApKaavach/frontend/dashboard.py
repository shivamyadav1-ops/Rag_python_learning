"""Streamlit demo application for the AP KAVACH Image Analysis pipeline."""

from __future__ import annotations

import json
from pathlib import Path
import sys

import cv2
import httpx
import streamlit as st

# Ensure project root is on sys.path when launched via `streamlit run frontend/dashboard.py`.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.preprocessing.image_processor import ImageValidationError
from app.schemas.response import ImageAnalysisResponse, TaskMode
from app.services.image_analysis_service import ImageAnalysisService


st.set_page_config(
    page_title="AP KAVACH — Image Analysis",
    page_icon="🛡️",
    layout="wide",
)


@st.cache_resource(show_spinner="Loading YOLO11n and PaddleOCR models...")
def get_local_service() -> ImageAnalysisService:
    """Load models once and reuse across Streamlit reruns."""
    return ImageAnalysisService()


def _analyze_via_api(
    api_url: str,
    raw_bytes: bytes,
    filename: str,
    mode: TaskMode,
) -> tuple[ImageAnalysisResponse, bytes | None]:
    """Send the image to the FastAPI backend and fetch the annotated image."""
    base = api_url.rstrip("/")
    with httpx.Client(timeout=120.0) as client:
        resp = client.post(
            f"{base}/api/v1/images/analyze",
            files={"file": (filename, raw_bytes, "application/octet-stream")},
            data={"mode": mode.value},
        )
        if resp.status_code != 200:
            try:
                err = resp.json().get("error", {})
                raise RuntimeError(f"{err.get('code', resp.status_code)}: {err.get('message', resp.text)}")
            except ValueError as exc:
                raise RuntimeError(f"API error ({resp.status_code}): {resp.text}") from exc

        result = ImageAnalysisResponse.model_validate(resp.json())
        annotated_bytes: bytes | None = None
        if result.annotated_image_url:
            ann_resp = client.get(f"{base}{result.annotated_image_url}")
            if ann_resp.status_code == 200:
                annotated_bytes = ann_resp.content
        return result, annotated_bytes


def main() -> None:
    st.title("🛡️ AP KAVACH — Image Analysis Module")
    st.caption(
        "Upload an image to run validation, preprocessing, task routing, "
        "YOLO11n object detection, PaddleOCR text extraction, and result merging."
    )

    # ── Sidebar Controls ──────────────────────────────────────────
    with st.sidebar:
        st.header("Pipeline Settings")

        backend_mode = st.radio(
            "Execution Backend",
            options=["Local Pipeline (Direct)", "FastAPI Server"],
            index=0,
            help="Local runs models directly in-process. FastAPI sends requests to uvicorn.",
        )

        api_url = "http://127.0.0.1:8000"
        if backend_mode == "FastAPI Server":
            api_url = st.text_input("FastAPI Base URL", value=api_url)

        mode_label = st.selectbox(
            "Task Routing Mode",
            options=[
                TaskMode.AUTO.value,
                TaskMode.BOTH.value,
                TaskMode.DETECTION_ONLY.value,
                TaskMode.OCR_ONLY.value,
            ],
            index=0,
            help=(
                "auto: runs YOLO then routes to full-image + crop OCR. "
                "both: runs both unconditionally. "
                "detection_only / ocr_only: runs a single branch."
            ),
        )
        selected_mode = TaskMode(mode_label)

        st.divider()
        st.markdown(
            "**Legend (Annotated Image)**\n"
            "- 🟩 **Solid Green**: Detected Objects\n"
            "- 🟦 **Dashed Blue**: OCR Text Regions"
        )

    # ── Image Input ───────────────────────────────────────────────
    uploaded_file = st.file_uploader(
        "Choose an image (JPG, JPEG, PNG, WEBP)",
        type=["jpg", "jpeg", "png", "webp"],
    )

    if uploaded_file is None:
        st.info("Upload an image above to start the analysis pipeline.")
        return

    raw_bytes = uploaded_file.getvalue()
    filename = uploaded_file.name

    if st.button("Analyze Image", type="primary", use_container_width=True):
        try:
            with st.spinner("Running validation, routing, detection, and OCR..."):
                if backend_mode == "Local Pipeline (Direct)":
                    service = get_local_service()
                    result = service.analyze(
                        raw_bytes=raw_bytes,
                        filename=filename,
                        mode=selected_mode,
                    )
                    ann_path = service.storage.get_annotated_path(result.image_id)
                    annotated_bytes = ann_path.read_bytes() if ann_path else None
                else:
                    result, annotated_bytes = _analyze_via_api(
                        api_url=api_url,
                        raw_bytes=raw_bytes,
                        filename=filename,
                        mode=selected_mode,
                    )

            st.session_state["last_result"] = result
            st.session_state["last_annotated_bytes"] = annotated_bytes
            st.session_state["last_original_bytes"] = raw_bytes
        except ImageValidationError as exc:
            st.error(f"Validation failed ({exc.code}): {exc.message}")
            return
        except Exception as exc:
            st.error(f"Analysis failed: {exc}")
            return

    # ── Render Results ────────────────────────────────────────────
    result: ImageAnalysisResponse | None = st.session_state.get("last_result")
    if result is None:
        st.image(raw_bytes, caption=f"Preview: {filename}", use_container_width=True)
        return

    annotated_bytes: bytes | None = st.session_state.get("last_annotated_bytes")
    original_bytes: bytes = st.session_state.get("last_original_bytes", raw_bytes)

    # Metrics row
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Detected Objects", result.summary.total_objects)
    c2.metric("Text Regions", result.summary.total_text_regions)
    c3.metric("Linked to Objects", result.summary.linked_text_count)
    c4.metric("Processing Time", f"{result.processing_time_ms:.0f} ms")

    # Task routing summary
    st.info(
        f"**Task Routing (`{result.routing.requested_mode.value}`):** "
        f"YOLO={'ON' if result.routing.run_detection else 'OFF'} | "
        f"OCR={'ON' if result.routing.run_ocr else 'OFF'} | "
        f"Crops={'ON' if result.routing.use_ocr_crops else 'OFF'} — "
        f"{result.routing.reason}"
    )

    # Visual comparison
    col_orig, col_ann = st.columns(2)
    with col_orig:
        st.subheader("Original Image")
        st.image(
            original_bytes,
            caption=f"{result.metadata.filename} ({result.metadata.width}×{result.metadata.height})",
            use_container_width=True,
        )
    with col_ann:
        st.subheader("Visual Annotations")
        if annotated_bytes:
            st.image(
                annotated_bytes,
                caption=f"Image ID: {result.image_id}",
                use_container_width=True,
            )
        else:
            st.warning("Annotated image unavailable.")

    # Detailed tabs
    tab_obj, tab_ocr, tab_json = st.tabs(
        ["Detected Objects", "Extracted Text (OCR)", "Structured JSON"]
    )

    with tab_obj:
        if result.detections:
            rows = [
                {
                    "Label": d.label,
                    "Confidence": f"{d.confidence:.2%}",
                    "BBox [x1, y1, x2, y2]": str(d.bbox),
                    "Associated Text": ", ".join(d.associated_texts) if d.associated_texts else "—",
                }
                for d in result.detections
            ]
            st.dataframe(rows, use_container_width=True, hide_index=True)
        else:
            st.write("No objects detected.")

    with tab_ocr:
        st.markdown("**Full Extracted Text**")
        st.text_area(
            "Full Text",
            value=result.full_text or "(No text recognized)",
            height=140,
            label_visibility="collapsed",
        )
        if result.ocr_results:
            ocr_rows = [
                {
                    "Raw Text": o.text,
                    "Normalized Text": o.normalized_text,
                    "Confidence": f"{o.confidence:.2%}",
                    "Source": o.source,
                    "BBox [x1, y1, x2, y2]": str(o.bbox),
                }
                for o in result.ocr_results
            ]
            st.dataframe(ocr_rows, use_container_width=True, hide_index=True)

    with tab_json:
        json_str = json.dumps(result.model_dump(), indent=2)
        st.download_button(
            label="Download Analysis JSON",
            data=json_str,
            file_name=f"{result.image_id}_analysis.json",
            mime="application/json",
        )
        st.code(json_str, language="json")


if __name__ == "__main__":
    main()
