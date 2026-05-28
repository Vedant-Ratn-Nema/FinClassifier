from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import asdict, dataclass, field
from typing import Iterable


@dataclass
class FileError:
    file_name: str
    error: str
    detail: str
    source_archive: str | None = None
    review_required: bool = True

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class PageClassification:
    item_id: str
    file_name: str
    page_number: int
    total_pages: int
    predicted_label: str | None
    confidence: float
    top_k: list[dict]
    finance_status: str
    review_required: bool
    review_reason: list[str]
    confidence_band: str
    margin: float
    source_archive: str | None = None
    confidence_source: str = "model"
    model_predicted_label: str | None = None
    model_confidence: float = 0.0
    model_top_k: list[dict] = field(default_factory=list)
    guardrail_applied: bool = False
    guardrail_label: str | None = None
    guardrail_confidence: float = 0.0
    guardrail_score: float = 0.0
    guardrail_reason: list[str] = field(default_factory=list)
    guardrail_evidence: dict = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return asdict(self)


def _file_key(page: PageClassification) -> tuple[str | None, str]:
    return (page.source_archive, page.file_name)


def _dominant(counter: Counter) -> str | None:
    if not counter:
        return None
    return counter.most_common(1)[0][0]


def build_response(
    page_results: Iterable[PageClassification],
    errors: Iterable[FileError],
    model_name: str,
    supported_labels: list[str],
) -> dict:
    pages = list(page_results)
    error_list = list(errors)
    grouped: dict[tuple[str | None, str], list[PageClassification]] = defaultdict(list)
    for page in pages:
        grouped[_file_key(page)].append(page)

    file_results = []
    for (source_archive, file_name), file_pages in sorted(grouped.items(), key=str):
        label_counts = Counter(page.predicted_label for page in file_pages if page.predicted_label)
        status_counts = Counter(page.finance_status for page in file_pages)
        review_pages = [page.page_number for page in file_pages if page.review_required]
        file_results.append(
            {
                "file_name": file_name,
                "source_archive": source_archive,
                "page_count": len(file_pages),
                "predicted_label": _dominant(label_counts),
                "label_counts": dict(label_counts),
                "finance_status": _dominant(status_counts),
                "finance_status_counts": dict(status_counts),
                "review_required": bool(review_pages),
                "review_pages": review_pages,
            }
        )

    page_dicts = [page.to_dict() for page in pages]
    error_dicts = [error.to_dict() for error in error_list]
    review_items = [
        page.to_dict() for page in pages if page.review_required
    ] + error_dicts

    label_distribution = Counter(page.predicted_label for page in pages if page.predicted_label)
    status_distribution = Counter(page.finance_status for page in pages)

    return {
        "batch_summary": {
            "total_files": len(file_results) + len(error_list),
            "classified_files": len(file_results),
            "total_pages": len(pages),
            "classified_pages": len(pages),
            "error_count": len(error_list),
            "review_count": len(review_items),
            "label_distribution": dict(label_distribution),
            "finance_status_distribution": dict(status_distribution),
        },
        "file_results": file_results,
        "page_results": page_dicts,
        "review_items": review_items,
        "errors": error_dicts,
        "model_name": model_name,
        "supported_labels": supported_labels,
    }
