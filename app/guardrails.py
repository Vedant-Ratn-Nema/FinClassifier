from __future__ import annotations

from collections import defaultdict
from dataclasses import asdict, dataclass
import math
import re
from typing import Iterable

from .config import DEFAULT_THRESHOLDS, RVL_LABELS
from .finance_rules import route_financial


@dataclass(frozen=True)
class GuardrailEvidence:
    label: str | None
    score: float
    runner_up_label: str | None
    runner_up_score: float
    confidence: float
    reasons: list[str]

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass(frozen=True)
class TextRule:
    name: str
    pattern: str
    weight: float


TEXT_RULES: dict[str, list[TextRule]] = {
    "invoice": [
        TextRule("tax_invoice", r"\btax\s+invoice\b", 8),
        TextRule("invoice_number", r"\binvoice\s*(no|number|#)\b", 6),
        TextRule("invoice_date", r"\binvoice\s+date\b", 4),
        TextRule("amount_payable", r"\bamount\s+payable\b", 5),
        TextRule("total_amount_due", r"\b(total\s+amount\s+(to\s+be\s+paid|due)|amount\s+due)\b", 4),
        TextRule("bill_payment", r"\b(pay\s+bill|payment\s+summary|pay\s+by)\b", 3),
        TextRule("tax_breakup", r"\b(cgst|sgst|igst|gstin|gst\s+registration|sac\s+code|hsn)\b", 4),
        TextRule("billing_period", r"\b(from\s+date|to\s+date|rental|net\s+charges)\b", 2),
        TextRule("invoice_terms", r"\bthis\s+invoice\b", 4),
    ],
    "budget": [
        TextRule("budget", r"\bbudget\b", 7),
        TextRule("forecast", r"\b(forecast|variance|appropriation)\b", 3),
        TextRule("fiscal_period", r"\b(fiscal\s+year|fy\s*\d{2,4}|quarterly\s+budget)\b", 3),
        TextRule("allocation", r"\b(allocation|allocated|planned\s+spend)\b", 2),
    ],
    "advertisement": [
        TextRule("advertisement", r"\badvertisement\b", 7),
        TextRule("promotion", r"\b(special\s+offer|limited\s+time|shop\s+now|buy\s+now)\b", 3),
        TextRule("discount", r"\b(discount|coupon|promo\s+code|sale)\b", 2),
    ],
    "specification": [
        TextRule("specification", r"\bspecification(s)?\b", 7),
        TextRule("requirements", r"\b(requirement(s)?|technical\s+spec|acceptance\s+criteria)\b", 4),
        TextRule("versioned_doc", r"\b(version|revision|scope\s+of\s+work)\b", 2),
    ],
    "resume": [
        TextRule("resume", r"\b(resume|curriculum\s+vitae|cv)\b", 8),
        TextRule("career_sections", r"\b(work\s+experience|professional\s+experience|education|skills)\b", 3),
    ],
    "memo": [
        TextRule("memo", r"\b(memo|memorandum)\b", 8),
        TextRule("memo_headers", r"\b(to|from|subject|cc)\s*:\s*", 2),
    ],
    "email": [
        TextRule("email_headers", r"\b(from|to|sent|subject)\s*:\s*", 3),
        TextRule("email_addresses", r"\b[\w.+-]+@[\w.-]+\.[a-z]{2,}\b", 2),
    ],
    "presentation": [
        TextRule("presentation", r"\bpresentation\b", 7),
        TextRule("slide_terms", r"\b(slide|agenda|q\s*&\s*a|thank\s+you)\b", 2),
    ],
    "scientific report": [
        TextRule("report", r"\b(scientific\s+report|research\s+report)\b", 7),
        TextRule("paper_sections", r"\b(abstract|methodology|experiment|results|conclusion|references)\b", 3),
    ],
    "scientific publication": [
        TextRule("publication", r"\b(journal|doi|proceedings|published\s+in)\b", 5),
        TextRule("publication_sections", r"\b(abstract|references|volume|issue)\b", 2),
    ],
    "questionnaire": [
        TextRule("questionnaire", r"\b(questionnaire|survey)\b", 7),
        TextRule("questionnaire_terms", r"\b(strongly\s+agree|strongly\s+disagree|please\s+answer)\b", 3),
    ],
    "form": [
        TextRule("form", r"\b(application|registration|claim|request)\s+form\b", 6),
        TextRule("fill_in", r"\b(please\s+fill|applicant|signature|date\s*:)\b", 2),
    ],
    "letter": [
        TextRule("letter_salutation", r"\bdear\s+[a-z]", 4),
        TextRule("letter_close", r"\b(sincerely|yours\s+faithfully|regards)\b", 3),
    ],
    "news article": [
        TextRule("news_article", r"\b(news|article|reported\s+by|byline)\b", 3),
    ],
}

FILENAME_RULES: dict[str, list[TextRule]] = {
    "invoice": [
        TextRule("filename_invoice", r"\binvoice\b", 7),
        TextRule("filename_inv_prefix", r"(^|[^a-z0-9])inv([^a-z0-9]|$)", 6),
        TextRule("filename_bill", r"\bbill\b", 4),
    ],
    "budget": [TextRule("filename_budget", r"\bbudget\b", 7)],
    "advertisement": [TextRule("filename_ad", r"\b(ad|advert|advertisement|promo)\b", 5)],
    "specification": [TextRule("filename_spec", r"\b(spec|specification|requirements)\b", 5)],
    "resume": [TextRule("filename_resume", r"\b(resume|cv)\b", 7)],
    "memo": [TextRule("filename_memo", r"\b(memo|memorandum)\b", 6)],
    "presentation": [TextRule("filename_presentation", r"\b(presentation|slides|deck)\b", 5)],
    "questionnaire": [TextRule("filename_questionnaire", r"\b(questionnaire|survey)\b", 5)],
    "form": [TextRule("filename_form", r"\bform\b", 4)],
    "letter": [TextRule("filename_letter", r"\bletter\b", 4)],
}

STRONG_EVIDENCE_SCORE = 11.0
MIN_EVIDENCE_MARGIN = 3.0
DOCUMENT_TEXT_WEIGHT = 0.55
PAGE_TEXT_WEIGHT = 1.0
FILENAME_WEIGHT = 1.25


def normalize_text(text: str | None) -> str:
    if not text:
        return ""
    return re.sub(r"\s+", " ", text.lower()).strip()


def document_text_by_file(pages: Iterable[object]) -> dict[tuple[str | None, str], str]:
    grouped: dict[tuple[str | None, str], list[str]] = defaultdict(list)
    for page in pages:
        text = getattr(page, "extracted_text", "")
        if text:
            grouped[(getattr(page, "source_archive", None), getattr(page, "file_name", ""))].append(text)
    return {key: "\n".join(parts) for key, parts in grouped.items()}


def _score_rules(
    label: str,
    text: str,
    rules: dict[str, list[TextRule]],
    prefix: str,
    multiplier: float,
) -> tuple[float, list[str]]:
    score = 0.0
    reasons = []
    for rule in rules.get(label, []):
        if re.search(rule.pattern, text, flags=re.IGNORECASE):
            weighted = rule.weight * multiplier
            score += weighted
            reasons.append(f"{prefix}:{rule.name}")
    return score, reasons


def infer_text_evidence(
    file_name: str,
    page_text: str | None = None,
    document_text: str | None = None,
) -> GuardrailEvidence:
    normalized_file = normalize_text(file_name)
    normalized_page = normalize_text(page_text)
    normalized_document = normalize_text(document_text)
    scores: dict[str, float] = {}
    reasons_by_label: dict[str, list[str]] = {}

    for label in RVL_LABELS:
        score = 0.0
        reasons: list[str] = []
        part_score, part_reasons = _score_rules(
            label,
            normalized_file,
            FILENAME_RULES,
            "filename",
            FILENAME_WEIGHT,
        )
        score += part_score
        reasons.extend(part_reasons)

        part_score, part_reasons = _score_rules(
            label,
            normalized_page,
            TEXT_RULES,
            "page_text",
            PAGE_TEXT_WEIGHT,
        )
        score += part_score
        reasons.extend(part_reasons)

        if normalized_document and normalized_document != normalized_page:
            part_score, part_reasons = _score_rules(
                label,
                normalized_document,
                TEXT_RULES,
                "document_text",
                DOCUMENT_TEXT_WEIGHT,
            )
            score += part_score
            reasons.extend(part_reasons)

        scores[label] = score
        reasons_by_label[label] = reasons

    ranked = sorted(scores.items(), key=lambda item: item[1], reverse=True)
    label, score = ranked[0]
    runner_up_label, runner_up_score = ranked[1]
    if score <= 0:
        return GuardrailEvidence(None, 0.0, None, 0.0, 0.0, [])

    confidence = 1 / (1 + math.exp(-(score - STRONG_EVIDENCE_SCORE) / 5))
    confidence = round(max(0.0, min(0.98, confidence)), 6)
    return GuardrailEvidence(
        label=label,
        score=round(score, 3),
        runner_up_label=runner_up_label if runner_up_score > 0 else None,
        runner_up_score=round(runner_up_score, 3),
        confidence=confidence,
        reasons=reasons_by_label[label],
    )


def should_override(prediction: dict, evidence: GuardrailEvidence) -> bool:
    if evidence.label is None:
        return False

    predicted_label = str(prediction.get("predicted_label", "")).lower()
    confidence = float(prediction.get("confidence", 0.0) or 0.0)

    if evidence.label == predicted_label:
        return False
    if evidence.score < STRONG_EVIDENCE_SCORE:
        return False
    if (evidence.score - evidence.runner_up_score) < MIN_EVIDENCE_MARGIN:
        return False

    # Very strong text/file evidence can override a visual prediction, but the
    # result remains flagged so the disagreement is auditable.
    if evidence.confidence >= 0.72:
        return True

    return confidence < DEFAULT_THRESHOLDS.high_confidence


def apply_guardrails(
    prediction: dict,
    file_name: str,
    page_text: str | None = None,
    document_text: str | None = None,
) -> dict:
    evidence = infer_text_evidence(
        file_name=file_name,
        page_text=page_text,
        document_text=document_text,
    )

    result = dict(prediction)
    result["model_predicted_label"] = prediction.get("predicted_label")
    result["model_confidence"] = prediction.get("confidence", 0.0)
    result["model_top_k"] = prediction.get("top_k", [])
    result["guardrail_applied"] = False
    result["guardrail_label"] = evidence.label
    result["guardrail_confidence"] = evidence.confidence
    result["guardrail_score"] = evidence.score
    result["guardrail_reason"] = evidence.reasons
    result["guardrail_evidence"] = evidence.to_dict()
    result["confidence_source"] = "model"

    if evidence.label == prediction.get("predicted_label"):
        result["guardrail_reason"] = [f"text_evidence_supports:{evidence.label}"] + evidence.reasons
        return result

    if not should_override(prediction, evidence):
        if evidence.label:
            result["review_reason"] = sorted(
                set(result.get("review_reason", []) + [f"text_evidence_suggests:{evidence.label}"])
            )
            result["review_required"] = result.get("review_required", False) or evidence.score >= STRONG_EVIDENCE_SCORE
        return result

    original_label = str(prediction.get("predicted_label", "unknown"))
    final_confidence = round(max(float(prediction.get("confidence", 0.0) or 0.0), evidence.confidence), 6)
    decision = route_financial([{"label": evidence.label, "score": final_confidence}])

    override_reason = f"guardrail_override:{original_label}->{evidence.label}"
    model_reasons = [
        f"model_reason:{reason}"
        for reason in result.get("review_reason", [])
    ]
    result.update(
        {
            "predicted_label": evidence.label,
            "confidence": final_confidence,
            "confidence_source": "text_guardrail",
            "guardrail_applied": True,
            "finance_status": decision.finance_status,
            "confidence_band": decision.confidence_band,
            "margin": decision.margin,
            "review_required": True,
            "review_reason": sorted(
                set(
                    model_reasons
                    + decision.review_reason
                    + [override_reason]
                )
            ),
            "guardrail_reason": [override_reason] + evidence.reasons,
        }
    )
    return result
