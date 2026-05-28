from __future__ import annotations

import csv
from io import StringIO


CSV_FIELDS = [
    "source_archive",
    "file_name",
    "page_number",
    "total_pages",
    "predicted_label",
    "confidence",
    "confidence_source",
    "model_predicted_label",
    "model_confidence",
    "guardrail_applied",
    "guardrail_label",
    "guardrail_confidence",
    "guardrail_score",
    "finance_status",
    "review_required",
    "review_reason",
    "guardrail_reason",
    "top_k",
]


def results_to_csv(result: dict) -> str:
    buffer = StringIO()
    writer = csv.DictWriter(buffer, fieldnames=CSV_FIELDS)
    writer.writeheader()

    for page in result.get("page_results", []):
        top_k = page.get("top_k", [])
        writer.writerow(
            {
                "source_archive": page.get("source_archive") or "",
                "file_name": page.get("file_name", ""),
                "page_number": page.get("page_number", ""),
                "total_pages": page.get("total_pages", ""),
                "predicted_label": page.get("predicted_label", ""),
                "confidence": page.get("confidence", ""),
                "confidence_source": page.get("confidence_source", ""),
                "model_predicted_label": page.get("model_predicted_label", ""),
                "model_confidence": page.get("model_confidence", ""),
                "guardrail_applied": page.get("guardrail_applied", ""),
                "guardrail_label": page.get("guardrail_label", ""),
                "guardrail_confidence": page.get("guardrail_confidence", ""),
                "guardrail_score": page.get("guardrail_score", ""),
                "finance_status": page.get("finance_status", ""),
                "review_required": page.get("review_required", ""),
                "review_reason": "; ".join(page.get("review_reason", [])),
                "guardrail_reason": "; ".join(page.get("guardrail_reason", [])),
                "top_k": "; ".join(
                    f"{item.get('label')}:{float(item.get('score', 0.0)):.4f}"
                    for item in top_k
                ),
            }
        )

    for error in result.get("errors", []):
        writer.writerow(
            {
                "source_archive": error.get("source_archive") or "",
                "file_name": error.get("file_name", ""),
                "page_number": "",
                "total_pages": "",
                "predicted_label": "ERROR",
                "confidence": "",
                "confidence_source": "",
                "model_predicted_label": "",
                "model_confidence": "",
                "guardrail_applied": "",
                "guardrail_label": "",
                "guardrail_confidence": "",
                "guardrail_score": "",
                "finance_status": "unsupported_financial_or_ood",
                "review_required": True,
                "review_reason": f"{error.get('error')}: {error.get('detail')}",
                "guardrail_reason": "",
                "top_k": "",
            }
        )

    return buffer.getvalue()
