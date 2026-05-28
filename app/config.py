from dataclasses import dataclass
import os


RVL_LABELS = [
    "letter",
    "form",
    "email",
    "handwritten",
    "advertisement",
    "scientific report",
    "scientific publication",
    "specification",
    "file folder",
    "news article",
    "budget",
    "invoice",
    "presentation",
    "questionnaire",
    "resume",
    "memo",
]

SUPPORTED_IMAGE_EXTENSIONS = {"png", "jpg", "jpeg", "tif", "tiff", "bmp", "webp"}
SUPPORTED_DOCUMENT_EXTENSIONS = {"pdf"}
SUPPORTED_ARCHIVE_EXTENSIONS = {"zip"}
SUPPORTED_EXTENSIONS = (
    SUPPORTED_IMAGE_EXTENSIONS
    | SUPPORTED_DOCUMENT_EXTENSIONS
    | SUPPORTED_ARCHIVE_EXTENSIONS
)

DEFAULT_MODEL_NAME = "microsoft/dit-large-finetuned-rvlcdip"
FALLBACK_MODEL_NAME = "microsoft/dit-base-finetuned-rvlcdip"

MAX_UPLOAD_BYTES = 80 * 1024 * 1024
MAX_ZIP_MEMBER_BYTES = 80 * 1024 * 1024
MAX_ZIP_MEMBERS = 250
PDF_RENDER_DPI = 144


@dataclass(frozen=True)
class ClassificationThresholds:
    top_k: int = 5
    high_confidence: float = 0.65
    low_confidence: float = 0.45
    weak_margin: float = 0.10
    strong_margin: float = 0.20


DEFAULT_THRESHOLDS = ClassificationThresholds()


def get_model_name() -> str:
    return os.getenv("MODEL_NAME", DEFAULT_MODEL_NAME)


def get_device() -> str:
    return os.getenv("MODEL_DEVICE", "auto")

