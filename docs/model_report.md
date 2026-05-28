# Model Report

## Goal

This prototype classifies scanned document images into the 16 RVL-CDIP classes and adds financial review routing for accounts-payable and finance-intake workflows. The main production use is not to replace review completely; it is to prioritize invoices and budgets, separate obvious non-financial documents, and escalate uncertain or unsupported financial documents.

## Why RVL-CDIP

RVL-CDIP is a strong assignment dataset because it is large, established, and balanced across common document image classes. It also includes two direct financial/business labels, `invoice` and `budget`, which makes it a practical base for finance intake routing.

It is also intentionally imperfect for the requested finance domain. That tension is valuable: a strong solution should explain what the model can support, what it cannot support, and how the prototype reduces overconfident misclassification.

## Supported Labels

The model returns only the official RVL-CDIP labels:

`letter`, `form`, `email`, `handwritten`, `advertisement`, `scientific report`, `scientific publication`, `specification`, `file folder`, `news article`, `budget`, `invoice`, `presentation`, `questionnaire`, `resume`, `memo`.

Native financial labels are limited to `invoice` and `budget`. Documents such as receipts, tax forms, bank statements, checks, purchase orders, and financial reports are not official RVL-CDIP classes.

## Financial Routing

The app adds a financial decision layer after model inference:

- `financial_confirmed`: top label is `invoice` or `budget` with high confidence and a strong margin.
- `financial_possible`: a financial label appears close in top-k, or the top label is a nearby business class such as `form`, `memo`, `letter`, `presentation`, or `scientific report`.
- `non_financial_supported`: confident RVL-CDIP class outside the financial/business set.
- `unsupported_financial_or_ood`: low-confidence, unsupported, corrupt, or likely out-of-distribution input.

Review is required for low confidence, weak top-1/top-2 margins, known confusing class pairs, financial-possible cases, unsupported files, and model/file processing errors.

## Good Use Cases

- Invoice routing for accounts payable.
- Budget packet triage.
- Mixed finance inbox classification from PDFs, scanned images, and ZIP batches.
- Human-review queue creation for uncertain documents.
- Back-office document intake where the model is a prioritization layer, not the final source of truth.

## Likely Misses

- Invoices may be confused with generic forms.
- Budgets may be confused with presentations or scientific reports.
- Tax forms are likely to map to `form`.
- Financial reports may map to `scientific report`, `presentation`, or `budget`.
- Receipts are unsupported and may be mapped unpredictably.
- Multi-document pages can produce one label even when multiple document types are present.
- Low-quality scans, skew, rotation, handwriting, stamps, cropped pages, blank pages, and photos of documents can reduce confidence.
- Multi-page PDFs may contain mixed classes, so the app reports per-page and per-file summaries rather than forcing one hidden batch label.

## Accuracy Strategy

The default model is `microsoft/dit-large-finetuned-rvlcdip`, a document-image transformer already fine-tuned on this dataset. That gives a much stronger local prototype than training a generic image transformer from scratch on a local machine.

Evaluation should report:

- overall accuracy
- macro and weighted F1
- per-class precision, recall, and F1
- confusion matrix
- focused financial metrics for `invoice`, `budget`, `form`, `memo`, `presentation`, and `scientific report`
- hard-case CSV with top-k predictions and review reasons

## Risk Controls

- Do not create fake labels for unsupported financial document types.
- Show top-k predictions, not only top-1.
- Require review for weak confidence or close financial alternatives.
- Preserve page-level predictions for PDFs/TIFFs.
- Export review CSV so risky cases are auditable.

