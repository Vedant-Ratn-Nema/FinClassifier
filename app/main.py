from __future__ import annotations

from pathlib import Path
import os

from fastapi import FastAPI, File, UploadFile
from fastapi.responses import FileResponse, JSONResponse, PlainTextResponse
from fastapi.staticfiles import StaticFiles

from .batch import FileError, PageClassification, build_response
from .classifier import DocumentClassifier, HeuristicDemoClassifier, ModelLoadError
from .config import RVL_LABELS, get_model_name
from .csv_export import results_to_csv
from .file_loader import UploadedBlob, normalize_uploads
from .guardrails import apply_guardrails, document_text_by_file


BASE_DIR = Path(__file__).resolve().parent.parent
STATIC_DIR = BASE_DIR / "static"

app = FastAPI(
    title="Financial Document Classifier",
    description="RVL-CDIP document image classifier with financial routing and review flags.",
    version="0.1.0",
)
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")

_classifier: DocumentClassifier | None = None


def get_classifier() -> DocumentClassifier:
    global _classifier
    if _classifier is None:
        if os.getenv("DEMO_CLASSIFIER", "").lower() in {"1", "true", "yes"}:
            _classifier = HeuristicDemoClassifier()
        else:
            _classifier = DocumentClassifier()
    return _classifier


@app.get("/", include_in_schema=False)
async def index() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/health")
async def health() -> dict:
    return {
        "status": "ok",
        "model_name": os.getenv("MODEL_NAME", get_model_name()),
        "demo_classifier": os.getenv("DEMO_CLASSIFIER", "").lower() in {"1", "true", "yes"},
        "guardrails_enabled": True,
        "supported_labels": RVL_LABELS,
    }


async def _read_uploads(files: list[UploadFile]) -> list[UploadedBlob]:
    blobs = []
    for upload in files:
        data = await upload.read()
        blobs.append(
            UploadedBlob(
                file_name=upload.filename or "",
                content_type=upload.content_type,
                data=data,
            )
        )
    return blobs


async def _classify_uploads(files: list[UploadFile]) -> tuple[dict, int]:
    blobs = await _read_uploads(files)
    pages, errors = normalize_uploads(blobs)
    document_text = document_text_by_file(pages)
    page_results: list[PageClassification] = []

    classifier = get_classifier()
    model_name = classifier.model_name

    for index, page in enumerate(pages, start=1):
        try:
            prediction = classifier.predict_image(page.image)
            prediction = apply_guardrails(
                prediction=prediction,
                file_name=page.file_name,
                page_text=page.extracted_text,
                document_text=document_text.get((page.source_archive, page.file_name), ""),
            )
            page_results.append(
                PageClassification(
                    item_id=f"{index}:{page.file_name}:page-{page.page_number}",
                    file_name=page.file_name,
                    source_archive=page.source_archive,
                    page_number=page.page_number,
                    total_pages=page.total_pages,
                    predicted_label=prediction["predicted_label"],
                    confidence=prediction["confidence"],
                    top_k=prediction["top_k"],
                    finance_status=prediction["finance_status"],
                    review_required=prediction["review_required"],
                    review_reason=prediction["review_reason"],
                    confidence_band=prediction["confidence_band"],
                    margin=prediction["margin"],
                    confidence_source=prediction.get("confidence_source", "model"),
                    model_predicted_label=prediction.get("model_predicted_label"),
                    model_confidence=prediction.get("model_confidence", 0.0),
                    model_top_k=prediction.get("model_top_k", []),
                    guardrail_applied=prediction.get("guardrail_applied", False),
                    guardrail_label=prediction.get("guardrail_label"),
                    guardrail_confidence=prediction.get("guardrail_confidence", 0.0),
                    guardrail_score=prediction.get("guardrail_score", 0.0),
                    guardrail_reason=prediction.get("guardrail_reason", []),
                    guardrail_evidence=prediction.get("guardrail_evidence", {}),
                    warnings=page.warnings,
                )
            )
        except ModelLoadError as exc:
            errors.append(
                FileError(
                    file_name=page.file_name,
                    source_archive=page.source_archive,
                    error="model_load_error",
                    detail=str(exc),
                )
            )
            break
        except Exception as exc:
            errors.append(
                FileError(
                    file_name=page.file_name,
                    source_archive=page.source_archive,
                    error="inference_error",
                    detail=str(exc),
                )
            )

    response = build_response(
        page_results=page_results,
        errors=errors,
        model_name=model_name,
        supported_labels=classifier.supported_labels,
    )
    status = 200 if response["batch_summary"]["classified_pages"] else 422
    return response, status


@app.post("/classify")
async def classify(files: list[UploadFile] = File(...)) -> JSONResponse:
    result, status = await _classify_uploads(files)
    return JSONResponse(result, status_code=status)


@app.post("/classify/csv")
async def classify_csv(files: list[UploadFile] = File(...)) -> PlainTextResponse:
    result, status = await _classify_uploads(files)
    csv_text = results_to_csv(result)
    headers = {"Content-Disposition": 'attachment; filename="classification_results.csv"'}
    return PlainTextResponse(csv_text, status_code=status, media_type="text/csv", headers=headers)
