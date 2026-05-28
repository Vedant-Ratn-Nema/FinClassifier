from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Iterable

from .config import ClassificationThresholds, DEFAULT_THRESHOLDS


FINANCIAL_PRIMARY_LABELS = {"invoice", "budget"}
FINANCIAL_NEARBY_LABELS = {
    "form",
    "memo",
    "letter",
    "presentation",
    "scientific report",
}

CONFUSING_PAIRS = {
    frozenset(("invoice", "form")),
    frozenset(("budget", "presentation")),
    frozenset(("budget", "scientific report")),
    frozenset(("form", "questionnaire")),
    frozenset(("letter", "memo")),
    frozenset(("email", "memo")),
}


@dataclass(frozen=True)
class FinanceDecision:
    finance_status: str
    review_required: bool
    review_reason: list[str]
    confidence_band: str
    top_label: str | None
    top_score: float
    margin: float

    def to_dict(self) -> dict:
        return asdict(self)


def _label(item: dict) -> str:
    return str(item.get("label", "")).strip().lower()


def _score(item: dict) -> float:
    try:
        return float(item.get("score", 0.0))
    except (TypeError, ValueError):
        return 0.0


def route_financial(
    top_k: Iterable[dict],
    thresholds: ClassificationThresholds = DEFAULT_THRESHOLDS,
) -> FinanceDecision:
    predictions = [
        {"label": _label(item), "score": _score(item)}
        for item in top_k
        if _label(item)
    ]
    predictions.sort(key=lambda item: item["score"], reverse=True)

    if not predictions:
        return FinanceDecision(
            finance_status="unsupported_financial_or_ood",
            review_required=True,
            review_reason=["no_predictions"],
            confidence_band="unknown",
            top_label=None,
            top_score=0.0,
            margin=0.0,
        )

    top = predictions[0]
    second = predictions[1] if len(predictions) > 1 else {"label": None, "score": 0.0}
    top_label = top["label"]
    top_score = top["score"]
    margin = top_score - second["score"]
    reasons: list[str] = []

    if top_score < thresholds.low_confidence:
        confidence_band = "low"
        reasons.append("low_confidence")
    elif top_score >= thresholds.high_confidence:
        confidence_band = "high"
    else:
        confidence_band = "medium"

    if margin < thresholds.weak_margin:
        reasons.append("weak_top1_top2_margin")

    top_pair = frozenset((top_label, second["label"])) if second["label"] else None
    if top_pair in CONFUSING_PAIRS and (
        margin < thresholds.strong_margin or top_score < thresholds.high_confidence
    ):
        reasons.append(f"known_confusing_pair:{top_label}_vs_{second['label']}")

    financial_hits = [
        item for item in predictions if item["label"] in FINANCIAL_PRIMARY_LABELS
    ]
    close_financial_hit = any(
        (top_score - item["score"]) <= thresholds.strong_margin
        for item in financial_hits
    )

    if (
        top_label in FINANCIAL_PRIMARY_LABELS
        and top_score >= thresholds.high_confidence
        and margin >= thresholds.strong_margin
    ):
        finance_status = "financial_confirmed"
    elif top_label in FINANCIAL_PRIMARY_LABELS:
        finance_status = "financial_possible"
        reasons.append("financial_label_not_strong_enough")
    elif close_financial_hit:
        finance_status = "financial_possible"
        reasons.append("financial_label_close_in_top_k")
    elif top_label in FINANCIAL_NEARBY_LABELS:
        finance_status = "financial_possible"
        reasons.append(f"business_adjacent_label:{top_label}")
    elif top_score < thresholds.low_confidence:
        finance_status = "unsupported_financial_or_ood"
        reasons.append("possible_unsupported_or_ood_document")
    else:
        finance_status = "non_financial_supported"

    review_required = bool(reasons) or finance_status in {
        "financial_possible",
        "unsupported_financial_or_ood",
    }

    return FinanceDecision(
        finance_status=finance_status,
        review_required=review_required,
        review_reason=sorted(set(reasons)),
        confidence_band=confidence_band,
        top_label=top_label,
        top_score=round(top_score, 6),
        margin=round(margin, 6),
    )
