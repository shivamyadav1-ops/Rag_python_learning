# AP KAVACH — Image Analysis Module

> **Working Reference & Implementation Guide**  
> **Scope:** Image analysis using object detection and OCR only. This document is a practical engineering plan for the image-analysis component of the AP KAVACH 48-hour Proof of Concept (PoC). It is not an official AP KAVACH specification.

---

## 1. Project Context

The RFP for **Design, Development and Deployment of AP KAVACH (Knowledge & Analytics for Vigilant Augmented Crime Handling)** describes a 48-hour Demo / Proof of Concept in **Section 5.4.1 — Technical Qualification Evaluation Criteria** (PDF page 34).

The RFP states that:
- Bidders will receive access to a sample CCTNS application database on a VM through VPN.
- Bidders must build a RAG model on the VM within 48 hours so that it can answer queries over the sample database.
- Image Analysis will also be asked to be performed on sample images.
- Ten queries will be evaluated. Each query carries five marks: three for the correct answer, one for justification, and one for presentation.
- The Demo / Proof of Concept is allocated 50 marks in the technical evaluation.

> [!IMPORTANT]
> **Important Boundary:** The cited RFP section does not specify image categories, image count, image formats, exact image-analysis questions, required object classes, OCR languages, a mandatory computer-vision model, or a required software stack. Confirm these details with the project/PoC team when the sample images and instructions are provided.

This README therefore defines a proposed implementation, not additional RFP requirements.

---

## 2. Module Objective

Build a small, reliable image-analysis service that accepts an image and returns two kinds of machine-readable observations:
1. **Object detection:** Identify supported object classes and their locations in the image.
2. **OCR (Optical Character Recognition):** Detect text regions and recognize the text contained in them.

The module should also provide an annotated copy of the image so that a reviewer can visually verify the results.

### 2.1 In Scope

- Image upload and validation.
- Image decoding and basic preprocessing.
- Object detection with a pretrained YOLO model.
- Text detection and recognition with PaddleOCR.
- Optional OCR comparison with Tesseract.
- Bounding boxes, labels, and confidence values.
- Structured JSON output.
- Annotated image generation.
- Basic API and demonstration UI.
- Evaluation using representative sample images.
- Clear error handling and logging.

### 2.2 Out of Scope for the First Version

- Vision-language models or multimodal chat models.
- Automatically deciding whether a person is guilty or whether an event is criminal.
- Face recognition or identity matching.
- Person re-identification or tracking across cameras.
- Weapon/firearm classification unless the actual task requires it and an appropriate, lawful dataset/model is approved.
- Training a large model from scratch.
- A complex distributed architecture, Kubernetes deployment, or a separate React frontend.
- Replacing the main CCTNS RAG system.

> [!NOTE]
> The first version should report observable model outputs, not make investigative conclusions.

---

## 3. Proposed Technology Stack

| Layer | Proposed Technology | Responsibility |
|---|---|---|
| **Language** | Python 3.11 | Main implementation language |
| **Image I/O** | Pillow | Read, validate, and save images |
| **Image Processing** | OpenCV | Resize, rotate, denoise, threshold, and prepare images |
| **Object Detection** | Ultralytics YOLO (nano/small model) | Detect supported object classes |
| **OCR** | PaddleOCR | Text-region detection and text recognition |
| **OCR Baseline** | Tesseract 5 | Optional comparison and fallback experiment |
| **API** | FastAPI | Expose image-analysis endpoints |
| **API Schemas** | Pydantic | Validate requests and responses |
| **Demo UI** | Streamlit | Upload images and display results |
| **PDF Handling** | PyMuPDF | Convert PDF pages to images if PDF input is required |
| **Tests** | pytest | Unit and integration tests |
| **Environment** | `uv` + virtual environment | Dependency and Python environment management |
| **Initial Storage** | Local filesystem | Store original and annotated images |
| **Optional Metadata DB** | PostgreSQL | Store image metadata and analysis records if persistence is needed |

### 3.1 Why This Stack?

- It keeps the prototype Python-based and relatively small.
- YOLO provides fast object detection and bounding boxes.
- PaddleOCR provides a robust text-detection and text-recognition pipeline.
- OpenCV supports image cleanup before OCR and detection.
- FastAPI separates the analysis engine from the user interface and makes later integration with the main AP KAVACH application easier.
- Streamlit is sufficient for a demonstration UI without spending time building a separate frontend.

### 3.2 Hardware Considerations

A laptop with 32 GB RAM is sufficient for development and CPU-based experimentation with small models. RAM alone does not provide GPU acceleration. GPU availability depends on the actual GPU hardware, drivers, and compatible deep-learning runtime.

**Recommended approach:**
1. Start with CPU inference and a small YOLO model.
2. Measure the time taken for each image.
3. Use the VM or a supported GPU machine if the PoC environment provides one.
4. Avoid downloading large models or datasets during the 48-hour exercise unless needed.
5. Test on the same kind of machine/environment that will run the demonstration.

The final deployment target is the VM specified for the PoC, so validate package installation, model availability, disk space, network restrictions, and inference speed there.

---

## 4. High-Level Architecture

```text
                 User / Demo UI / Main AP KAVACH app
                                |
                                v
                         FastAPI endpoint
                                |
                                v
                      Image validation layer
                                |
                                v
                     Original image storage
                                |
                                v
                     Image preprocessing
                      (OpenCV + Pillow)
                                |
                 +--------------+--------------+
                 |                             |
                 v                             v
          Object detection                 OCR pipeline
           (YOLO model)                   (PaddleOCR)
                 |                             |
                 v                             v
       Labels + confidence +           Text + confidence +
       bounding boxes                   text bounding boxes
                 |                             |
                 +--------------+--------------+
                                |
                                v
                      Result normalization
                                |
                    +-----------+-----------+
                    |                       |
                    v                       v
              Annotated image          Structured JSON
                    |                       |
                    +-----------+-----------+
                                |
                                v
                      API response / UI display
                                |
                                v
                    Optional metadata persistence
```

Object detection and OCR are separate tasks. They can run sequentially in the first implementation. Once each pipeline works independently, they can be run concurrently if performance measurements justify the extra complexity.

---

## 5. End-to-End Processing Flow

### Step 1 — Receive an Image
The user uploads an image through the UI or sends it to the API.

Accept only the formats that the application explicitly supports, for example:
- JPG / JPEG
- PNG
- WEBP (optional)

If PDF input is required, treat it as a separate input path: convert the selected page to an image using PyMuPDF and then send that image through the same pipeline.

### Step 2 — Validate the Input
Validate:
- File extension and actual decoded format.
- File size.
- Image dimensions.
- Whether the image can be decoded.
- Whether the image is empty or corrupted.

Do not trust the filename or client-provided MIME type alone. Set reasonable file-size and pixel-count limits to reduce memory-exhaustion risk.

### Step 3 — Preserve the Original
Store the original file without overwriting it. Create a unique `image_id` for every upload. Record useful metadata such as:
- Image ID.
- Original filename (sanitized).
- Stored path or object key.
- File format.
- Width and height.
- Upload timestamp.
- File checksum (optional).

The original should remain available for comparison with the annotated output.

### Step 4 — Preprocess
Use Pillow/OpenCV to:
- Decode the image.
- Correct orientation where metadata provides it.
- Convert color format if required by the model.
- Resize while preserving aspect ratio where appropriate.
- Create OCR-specific variants when necessary, such as grayscale, contrast-enhanced, denoised, or thresholded versions.

Do not apply every preprocessing operation blindly. Keep the original and compare the OCR result with selected preprocessing variants. Excessive thresholding or denoising can remove useful details.

### Step 5 — Run Object Detection
Pass the image to the YOLO detector.

For every detection, retain:
- Class label.
- Class ID.
- Confidence score.
- Bounding box coordinates.

A bounding box should use one documented coordinate convention. This project should use pixel coordinates in the original image:

```text
[x_min, y_min, x_max, y_max]
```

Ensure coordinates are mapped back correctly if the model resized the image internally.

### Step 6 — Run OCR
Pass the image, or a suitable preprocessed version, to PaddleOCR.

For every OCR result, retain:
- Recognized text.
- Confidence score.
- Text-region bounding box.
- Optional page/region identifier.

OCR output should preserve the raw recognized text. A separate normalized field may be added for searching, but do not silently replace the original recognition.

### Step 7 — Normalize Results
Convert detector and OCR outputs into a stable response schema. Do not make the UI depend directly on the internal output format of YOLO or PaddleOCR.

### Step 8 — Create an Annotated Image
Draw:
- Object bounding boxes and labels.
- OCR region boxes and recognized text (where readable).
- Optional confidence values.

Use different visual styles for object detections and OCR regions so the two result types can be distinguished. Keep annotation rendering separate from model inference.

### Step 9 — Return and Persist
Return the structured result and a reference to the annotated image. Persist metadata and JSON output if required. Keep original image, annotated image, and analysis JSON associated through the same `image_id`.

---

## 6. Object Detection

### 6.1 What Object Detection Returns

Object detection answers:
- What supported object classes were detected?
- Where were they detected?
- How confident was the model?

It does not automatically establish the object's identity, ownership, purpose, or involvement in an incident.

### 6.2 Model Recommendation

Start with a small pretrained Ultralytics YOLO model (nano or small variant) for a quick baseline.

The exact model version and weights should be selected after checking:
- Compatibility with the installed Ultralytics package.
- Model performance on the supplied sample images.
- Runtime and memory requirements.
- Model and dataset licence terms.
- Whether the model's supported classes match the task.

A generic pretrained model is a baseline. It may not recognize specialized classes relevant to a police workflow. Do not assume a COCO-trained model can detect every object that may appear in an investigation image.

### 6.3 Object-Detection Datasets

Use public datasets for initial experimentation, then evaluate on the actual challenge samples.

| Dataset | Potential Use | Important Limitation |
|---|---|---|
| **COCO** | General everyday object detection baseline | Its class list is limited; it is not a police-specific dataset. |
| **Open Images** | Broader object categories and detection annotations | Check the exact class coverage, annotation quality, and licence. |
| **Custom labelled sample images** | Adaptation and evaluation for the actual PoC classes | Requires permission, consistent labels, and careful annotation. |

**Dataset strategy:**
1. Run the pretrained detector on a few sample images.
2. List the classes that the task actually needs.
3. Compare required classes with the model's class list.
4. If classes are missing or performance is poor, collect an approved and representative dataset.
5. Annotate bounding boxes using a consistent tool and label guide.
6. Split data into training, validation, and test sets without near-duplicate images leaking across splits.
7. Fine-tune only if time, hardware, data volume, and permission allow it.

> [!CAUTION]
> Do not download or use sensitive investigation images from unofficial sources. Use only authorized, legally usable data and follow the data-handling instructions of the project.

### 6.4 Detection Evaluation

For a labelled test set, evaluate:
- Precision.
- Recall.
- mAP (mean Average Precision).
- False positives and false negatives.
- Per-class performance.
- Inference time per image.

For a small PoC, also manually inspect annotated outputs. A single overall score can hide poor performance on an important class.

---

## 7. OCR Pipeline

### 7.1 What OCR Returns

OCR has two related stages:
1. **Text detection:** Locate regions that contain text.
2. **Text recognition:** Convert the detected text image region into characters.

The output should include the recognized text, confidence, and location of the text region.

### 7.2 Primary OCR Recommendation: PaddleOCR

Use PaddleOCR as the primary OCR engine for the first prototype. It provides text detection and recognition in one pipeline and supports multiple language models. Confirm the exact language-model availability and installation requirements for the language(s) present in the supplied images.

Possible text content may include printed forms, labels, signs, numbers, and document text. These are examples for testing, not confirmed RFP image categories.

### 7.3 Tesseract as a Baseline

Tesseract 5 can be used as a comparison engine. It is useful to compare recognition quality on clean printed text and selected language packs.

Do not build two production OCR pipelines before the first one works. First establish PaddleOCR output, then use Tesseract on a small evaluation set to understand whether it provides a useful fallback.

### 7.4 OCR Language Plan

Do not assume that one language model will handle every script equally well.

**When sample images arrive:**
1. Identify the scripts and languages actually present.
2. Test PaddleOCR with the corresponding supported model(s).
3. Test mixed-language samples separately.
4. Record common errors such as missing characters, incorrect digits, spacing errors, and confusion between similar characters.
5. If Telugu or another regional language is present, verify that the exact PaddleOCR model supports it and evaluate it on real examples.
6. Keep original recognized text and any normalized text separately.

> [!NOTE]
> For handwritten text, expect lower accuracy than clean printed text. Handwriting recognition is not part of the initial scope unless the supplied sample images require it.

### 7.5 OCR Datasets

| Dataset / Source | Potential Use | Limitation / Note |
|---|---|---|
| **ICDAR Robust Reading Competition datasets** | Printed scene-text detection and recognition experiments | Dataset editions differ; check language, task, and licence. |
| **IIIT-5K / other scene-text datasets** | Printed text recognition experiments | Not a substitute for the actual project sample distribution. |
| **Project-provided sample images** | Most relevant final evaluation set | Use only according to project permissions. |
| **Custom OCR annotations** | Evaluate the exact scripts, layouts, and image conditions | Requires accurate transcription and region annotations. |

For Telugu or other regional scripts, locate a dataset that actually contains the required script and task. Do not treat a Hindi dataset as a Telugu dataset. If no suitable public dataset is available, create a small, approved, manually transcribed evaluation set from the supplied samples.

### 7.6 OCR Evaluation

Use:
- Character Error Rate (CER).
- Word Error Rate (WER), where word segmentation is meaningful.
- Exact-match accuracy for important short fields, if applicable.
- Text-region detection quality.
- Processing time.
- Manual review of critical strings.

**Formulas:**

$$\text{CER} = \frac{\text{Substitutions} + \text{Deletions} + \text{Insertions}}{\text{Total characters in reference text}}$$

$$\text{WER} = \frac{\text{Substitutions} + \text{Deletions} + \text{Insertions}}{\text{Total words in reference text}}$$

Compare recognized text against a manually verified ground-truth transcription. OCR confidence is not the same as correctness.

---

## 8. Suggested API Design

Keep the API small for the PoC.

### 8.1 Health Endpoint

```http
GET /health
```

**Example response:**
```json
{
  "status": "ok",
  "service": "ap-kavach-image-analysis"
}
```

### 8.2 Analyze Image Endpoint

```http
POST /api/v1/images/analyze
```
- **Content type:** `multipart/form-data`
- **Field:** `file`
- **Optional query/body settings:** enable object detection, enable OCR, confidence thresholds.

**Example response shape:**
```json
{
  "image_id": "img_01",
  "status": "completed",
  "image": {
    "filename": "sample.jpg",
    "width": 1920,
    "height": 1080,
    "format": "JPEG"
  },
  "object_detection": {
    "model": "configured-yolo-model",
    "total_objects": 2,
    "detections": [
      {
        "label": "person",
        "class_id": 0,
        "confidence": 0.91,
        "bbox": [120, 80, 420, 900]
      },
      {
        "label": "car",
        "class_id": 2,
        "confidence": 0.87,
        "bbox": [650, 400, 1300, 950]
      }
    ]
  },
  "ocr": {
    "engine": "PaddleOCR",
    "total_text_regions": 1,
    "results": [
      {
        "text": "EXAMPLE TEXT",
        "confidence": 0.94,
        "bbox": [700, 100, 1050, 180]
      }
    ]
  },
  "artifacts": {
    "annotated_image": "/outputs/annotated/img_01.jpg"
  },
  "warnings": []
}
```

*Note: This is an illustrative schema only. The labels, text, confidence values, and coordinates above are sample values, not expected results.*

### 8.3 Error Response

Use a consistent error shape:
```json
{
  "status": "failed",
  "error": {
    "code": "INVALID_IMAGE",
    "message": "The uploaded file could not be decoded as a supported image."
  }
}
```

**Suggested error codes:**
- `INVALID_FILE_TYPE`
- `FILE_TOO_LARGE`
- `INVALID_IMAGE`
- `IMAGE_TOO_LARGE`
- `MODEL_NOT_AVAILABLE`
- `ANALYSIS_FAILED`
- `STORAGE_ERROR`

Do not return stack traces or internal filesystem paths to the client.

---

## 9. Suggested Project Structure

```text
ap_kavach_image_analysis/
├── app/
│   ├── main.py
│   ├── api/
│   │   └── routes.py
│   ├── core/
│   │   └── config.py
│   ├── schemas/
│   │   └── response.py
│   ├── preprocessing/
│   │   └── image_processor.py
│   ├── object_detection/
│   │   ├── detector.py
│   │   └── visualizer.py
│   ├── ocr/
│   │   ├── engine.py
│   │   └── text_processor.py
│   ├── services/
│   │   └── image_analysis_service.py
│   └── storage/
│       └── image_storage.py
├── frontend/
│   └── dashboard.py
├── datasets/
│   ├── object_detection/
│   └── ocr/
├── models/
│   └── detection/
├── outputs/
│   ├── annotated/
│   └── json/
├── tests/
│   ├── test_preprocessing.py
│   ├── test_detector.py
│   ├── test_ocr.py
│   └── test_api.py
├── .env.example
├── .gitignore
├── pyproject.toml
└── README.md
```

### 9.1 Module Responsibilities

| File | Responsibility |
|---|---|
| `main.py` | Create the FastAPI application |
| `api/routes.py` | Define HTTP endpoints and accept uploads |
| `core/config.py` | Read configuration and environment variables |
| `schemas/response.py` | Define Pydantic response models |
| `preprocessing/image_processor.py` | Validate, decode, resize, and preprocess images |
| `object_detection/detector.py` | Load YOLO once and run inference |
| `object_detection/visualizer.py` | Draw detection boxes and labels |
| `ocr/engine.py` | Load PaddleOCR once and run OCR |
| `ocr/text_processor.py` | Normalize OCR output without losing raw text |
| `services/image_analysis_service.py` | Orchestrate preprocessing, detection, OCR, and output |
| `storage/image_storage.py` | Store original, annotated, and JSON files |
| `frontend/dashboard.py` | Streamlit demonstration interface |

> [!TIP]
> Keep model initialization outside the per-request function where possible. Loading a model for every uploaded image wastes time and memory.

---

## 10. Environment Setup

Use Python 3.11 for a compatibility-oriented starting point. Confirm the supported Python and runtime versions for the selected PaddlePaddle/PaddleOCR releases before installation.

### 10.1 Create the Project

```bash
mkdir ap_kavach_image_analysis
cd ap_kavach_image_analysis

uv venv --python 3.11
source .venv/bin/activate
```

*If `uv` is not installed, install it using its official installation instructions or use Python's built-in `venv` and `pip`.*

### 10.2 Install Basic Packages

```bash
uv pip install ultralytics
uv pip install opencv-python pillow
uv pip install fastapi uvicorn
uv pip install python-multipart pydantic
uv pip install streamlit
uv pip install pymupdf
uv pip install pytest
```

### 10.3 Install PaddleOCR

PaddleOCR requires a compatible PaddlePaddle runtime. Install the CPU or GPU runtime using the official PaddlePaddle installation instructions for your operating system, Python version, and hardware. Then install PaddleOCR:

```bash
uv pip install paddleocr
```

> [!WARNING]
> Do not assume that installing `paddleocr` alone has installed the correct PaddlePaddle runtime. Verify imports and run a small inference test before proceeding.

### 10.4 Install Tesseract (Optional Baseline)

**On Ubuntu:**
```bash
sudo apt update
sudo apt install tesseract-ocr
```

**Python wrapper:**
```bash
uv pip install pytesseract
```

Install the relevant Tesseract language data packages separately if the evaluation requires languages beyond the default installation.

### 10.5 Verify the Environment

```bash
python --version
python -c "import cv2; print('OpenCV:', cv2.__version__)"
python -c "import ultralytics; print('Ultralytics import: OK')"
python -c "from paddleocr import PaddleOCR; print('PaddleOCR import: OK')"
python -c "from fastapi import FastAPI; print('FastAPI import: OK')"
```

If an import fails, resolve the environment issue before implementing the full pipeline. Record package versions in the project configuration once the working environment is stable.

---

## 11. Implementation Roadmap

Implement one working vertical slice at a time. Avoid writing the whole application before testing the models.

### Phase 1 — Project Setup
- [ ] Create the repository and virtual environment.
- [ ] Install core packages.
- [ ] Create the folder structure.
- [ ] Add configuration and `.gitignore`.
- [ ] Verify image loading with Pillow and OpenCV.

**Deliverable:** A Python program can load an image and report its dimensions.

### Phase 2 — Object Detection Baseline
- [ ] Load a small pretrained YOLO model.
- [ ] Run inference on one image.
- [ ] Print labels, confidence, and bounding boxes.
- [ ] Draw boxes on a copy of the image.
- [ ] Save the annotated image.
- [ ] Test several different images.
- [ ] Record inference time and incorrect detections.

**Deliverable:** Working object detection with JSON-like results and an annotated image.

### Phase 3 — OCR Baseline
- [ ] Install a compatible PaddlePaddle runtime.
- [ ] Initialize PaddleOCR once.
- [ ] Run OCR on a clear printed-text image.
- [ ] Return text, confidence, and bounding boxes.
- [ ] Test original and selected preprocessed variants.
- [ ] Test the actual scripts/languages in the sample images.
- [ ] Optionally compare a small subset with Tesseract.

**Deliverable:** Working OCR with recognized text and region coordinates.

### Phase 4 — Integration
- [ ] Create a shared image-analysis service.
- [ ] Add a stable response schema.
- [ ] Run detection and OCR on the same input.
- [ ] Map all coordinates to the original image dimensions.
- [ ] Generate a combined annotated image.
- [ ] Handle failures from one pipeline without corrupting the other result.
- [ ] Add processing-time measurements.

**Deliverable:** One function accepts an image and returns detection results, OCR results, and an annotated image.

### Phase 5 — API and Demo UI
- [ ] Add `GET /health`.
- [ ] Add `POST /api/v1/images/analyze`.
- [ ] Validate uploads and return clear errors.
- [ ] Build a minimal Streamlit upload page.
- [ ] Display the original and annotated images.
- [ ] Display detected objects and OCR text in tables.
- [ ] Display warnings and model confidence values.

**Deliverable:** A reviewer can upload an image and inspect the output.

### Phase 6 — Evaluation and PoC Readiness
- [ ] Build a small evaluation set from authorized sample images.
- [ ] Manually annotate required objects and transcribe text.
- [ ] Calculate detection and OCR metrics where ground truth is available.
- [ ] Review false positives and false negatives.
- [ ] Test low-light, blur, rotation, small text, and clutter where relevant.
- [ ] Measure average and worst-case processing time.
- [ ] Verify the service on the actual VM.
- [ ] Prepare a short demonstration sequence and known limitations.

**Deliverable:** A repeatable demonstration with evidence of what the system detected and recognized.

---

## 12. Suggested 48-Hour Work Allocation

This is a suggested schedule for the image-analysis workstream, not a schedule stated by the RFP. Coordinate it with the team responsible for the CCTNS RAG component and shared VM.

| Time | Focus | Expected Result |
|---|---|---|
| **0–2 hours** | Inspect sample images, confirm formats/languages/classes, set up environment | Confirmed scope and runnable environment |
| **2–7 hours** | YOLO baseline and annotation | Object detection working |
| **7–12 hours** | PaddleOCR baseline and language tests | OCR working |
| **12–17 hours** | Preprocessing experiments and error review | Better results on actual samples |
| **17–22 hours** | Integrate outputs and response schema | Single analysis service |
| **22–27 hours** | FastAPI endpoints | API working |
| **27–32 hours** | Streamlit demo | End-to-end upload and result display |
| **32–38 hours** | Evaluation and bug fixes | Measured quality and corrected failures |
| **38–43 hours** | VM deployment and integration checks | Runs in PoC environment |
| **43–48 hours** | Rehearsal, documentation, contingency | Stable demonstration |

If the VM or package installation is slow, reduce optional work such as Tesseract comparison and custom model training. Prioritize a working, tested pipeline over adding more frameworks.

---

## 13. Evaluation Checklist

### Object Detection
| Check | What to Record |
|---|---|
| **Correct class** | Was the detected class correct? |
| **Localization** | Does the box cover the object accurately? |
| **False positive** | Was an object reported when it was not present? |
| **False negative** | Was a visible target object missed? |
| **Confidence** | Was the score retained and displayed? |
| **Speed** | How long did inference take? |

### OCR
| Check | What to Record |
|---|---|
| **Text detection** | Was the text region located? |
| **Recognition** | Was the text transcribed correctly? |
| **Script/language** | Which language or script was tested? |
| **Character errors** | Substitutions, insertions, deletions |
| **Region location** | Does the box cover the text? |
| **Speed** | How long did OCR take? |

### End-to-End
- [ ] The original image is preserved.
- [ ] The annotated image is readable.
- [ ] Object and OCR boxes are distinguishable.
- [ ] Coordinates refer to the original image.
- [ ] The JSON response follows one schema.
- [ ] Empty detection/OCR results are handled correctly.
- [ ] Invalid files return a useful error.
- [ ] A failure in OCR does not silently erase successful object detections (and vice versa).
- [ ] Processing time and warnings are visible.
- [ ] Results can be traced to the correct `image_id`.

---

## 14. Example Response Interpretation

Suppose the output contains:
- `label` = `"person"`
- `confidence` = `0.91`
- `bbox` = `[120, 80, 420, 900]`
- `OCR text` = `"AB12CD3456"`

**A careful explanation is:**
> The configured object detector returned a detection labelled "person" with confidence 0.91 in the specified image region. The OCR engine returned the text "AB12CD3456" for the indicated text region with its own confidence score. These are automated observations and should be checked against the original image.

**Avoid unsupported statements such as:**
- ❌ *"This person is the suspect."*
- ❌ *"This vehicle belongs to the suspect."*
- ❌ *"The detected object proves a crime occurred."*
- ❌ *"The OCR result is definitely correct."*

The models identify patterns in pixels. They do not establish identity, intent, ownership, authenticity, or legal conclusions.

---

## 15. Security, Privacy, and Responsible Handling

Images used in a police-related workflow may contain personal or sensitive information. Follow the data owner's rules and the project's approved security process:

- Use only authorized images and datasets.
- Do not upload case images to public websites or third-party services without explicit approval.
- Do not commit real case images, credentials, or sensitive outputs to Git.
- Restrict access to uploaded originals and analysis results.
- Sanitize filenames and generate server-side identifiers.
- Validate file size, file type, and image dimensions.
- Keep logs free of unnecessary image content and personal information.
- Define retention and deletion rules with the project owner.
- Preserve provenance and avoid altering the original.
- Treat model output as an aid for human review, not as a final finding.

---

## 16. Integration with the Main AP KAVACH RAG System

The image-analysis module should be independently testable and expose a stable API. The larger application can call it when an image needs analysis.

A later integration can store structured observations in the application database, for example:
- Image ID and file reference.
- Object labels, confidence, and bounding boxes.
- OCR text, confidence, and text-region coordinates.
- Model name and version.
- Analysis timestamp.
- Review status and reviewer corrections, if the application supports them.

The RAG system may retrieve these structured observations as supporting data when answering a question. It should distinguish between:
- Text actually recognized by OCR.
- Objects detected by the model.
- Human-verified/corrected observations.
- Conclusions that cannot be supported by these outputs.

Do not add a vector database to the image module by default. First integrate through structured JSON/database records or the existing application API. Add embeddings only if the wider architecture has a clear retrieval requirement for image-derived text or metadata.

---

## 17. Configuration Suggestions

Keep changeable settings outside the code.

**Example `.env.example`:**
```env
APP_NAME=ap-kavach-image-analysis
APP_ENV=development
MAX_UPLOAD_MB=15
YOLO_MODEL_PATH=models/detection/model.pt
YOLO_CONFIDENCE=0.25
OCR_ENGINE=paddleocr
OUTPUT_DIR=outputs
```

These are starting values, not official project settings. Adjust upload limits, model paths, and confidence thresholds after reviewing the sample data and VM constraints.

> [!CAUTION]
> Never commit real secrets or credentials. The `.env` file should always be ignored by Git.

---

## 18. Common Problems and Troubleshooting

| Problem | Likely Cause | First Action |
|---|---|---|
| **PaddleOCR import/runtime error** | Incompatible PaddlePaddle, Python, or PaddleOCR versions | Re-check official compatibility and install the matching runtime |
| **Model downloads fail** | VM has restricted internet access | Arrange approved model transfer/cache before the PoC |
| **Slow inference** | CPU-only execution, large image, or large model | Use a smaller model, resize carefully, measure each stage |
| **OCR misses text** | Blur, small text, rotation, low contrast, unsupported script | Inspect crops and test controlled preprocessing variants |
| **OCR returns incorrect digits** | Similar-looking characters or low-resolution text | Preserve crop, compare engines, require human verification |
| **YOLO misses a required class** | Class not in model vocabulary or insufficient training data | Inspect class list; source approved labelled examples if needed |
| **Boxes are misplaced** | Resizing/coordinate conversion error | Test coordinate mapping against original dimensions |
| **Memory use grows** | Models loaded per request or images not released | Load models once; avoid unnecessary image copies |
| **API rejects valid upload** | MIME/extension validation too strict | Validate decoded format and permitted formats consistently |

---

## 19. Definition of Done for the First Prototype

The first prototype can be considered ready for an internal demonstration when:
1. A user can upload a supported image.
2. The service validates and preserves the original.
3. YOLO returns object labels, confidence scores, and bounding boxes.
4. PaddleOCR returns recognized text, confidence scores, and text-region boxes.
5. Both result types are returned in a consistent JSON response.
6. An annotated image is generated and displayed.
7. Invalid inputs and model failures produce clear errors.
8. The service runs in the intended VM environment.
9. The team has tested the system on the actual sample images.
10. Known limitations are documented and the demonstration does not overstate model conclusions.

This definition of done is a proposed engineering checklist. The RFP's formal scoring details remain those stated in Section 5.4.1.

---

## 20. Useful Official References

Check current installation instructions and licences before pinning dependencies or redistributing model weights:
- [Ultralytics documentation](https://docs.ultralytics.com/)
- [OpenCV documentation](https://docs.opencv.org/)
- [PaddleOCR documentation](https://www.paddleocr.ai/)
- [PaddlePaddle installation guide](https://www.paddlepaddle.org.cn/)
- [Tesseract documentation](https://tesseract-ocr.github.io/)
- [FastAPI documentation](https://fastapi.tiangolo.com/)
- [Streamlit documentation](https://docs.streamlit.io/)
- [PyMuPDF documentation](https://pymupdf.readthedocs.io/)
- [COCO dataset](https://cocodataset.org/)
- [Open Images](https://storage.googleapis.com/openimages/web/index.html)
- [ICDAR Robust Reading Competition](https://rrc.cvc.uab.es/)

Dataset and model availability, terms, supported languages, and installation commands can change. Verify them at the time of implementation.

---

## 21. Immediate Next Steps

Before writing the full application, do these tasks in order:
1. **Obtain and inspect** the actual sample images and any written image-analysis questions.
2. **Make a small inventory:** Image format, resolution, language/script, visible text, and object classes the task asks you to detect.
3. **Confirm environment capabilities:** Whether the VM has internet access, GPU access, and enough disk space for model weights.
4. **Create the Python 3.11 environment** and verify OpenCV, YOLO, PaddlePaddle, and PaddleOCR imports.
5. **Build and test** one YOLO inference script.
6. **Build and test** one PaddleOCR inference script.
7. **Integrate** both into FastAPI and the demo UI.

> [!IMPORTANT]
> The actual sample images and evaluation questions should determine the classes, OCR languages, preprocessing, and model choice. Do not spend the 48-hour window training models or collecting large datasets before confirming what the evaluation images require.
