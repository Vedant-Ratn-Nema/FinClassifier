# Financial Document Classifier Prototype

Local prototype for classifying scanned business and financial documents with an RVL-CDIP document transformer. It supports single files, multi-file upload, PDFs, multi-page TIFFs, and ZIP batches.

## What It Does

- Uses `microsoft/dit-large-finetuned-rvlcdip` by default.
- Accepts `png`, `jpg`, `jpeg`, `tif`, `tiff`, `bmp`, `webp`, `pdf`, and `zip`.
- Converts every upload into page images before inference.
- Returns per-page, per-file, and batch-level results.
- Adds financial routing on top of RVL-CDIP labels:
  - `financial_confirmed`
  - `financial_possible`
  - `non_financial_supported`
  - `unsupported_financial_or_ood`
- Flags low confidence, weak margins, confusing class pairs, unsupported files, and corrupt inputs for review.
- Provides a browser UI and JSON/CSV API responses.

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

For a fast offline UI smoke test without downloading model weights:

```bash
DEMO_CLASSIFIER=1 uvicorn app.main:app --reload --port 8000
```

For real inference:

```bash
uvicorn app.main:app --reload --port 8000
```

Open `http://127.0.0.1:8000`.

The first real inference downloads the Hugging Face model unless it is already cached. Use a smaller model on limited hardware:

```bash
MODEL_NAME=microsoft/dit-base-finetuned-rvlcdip uvicorn app.main:app --reload --port 8000
```

## API

Classify one or more files:

```bash
curl -X POST http://127.0.0.1:8000/classify \
  -F "files=@sample_invoice.pdf" \
  -F "files=@batch.zip"
```

Download CSV directly:

```bash
curl -X POST http://127.0.0.1:8000/classify/csv \
  -F "files=@sample_invoice.pdf" \
  -o classification_results.csv
```

Response shape:

```json
{
  "batch_summary": {},
  "file_results": [],
  "page_results": [],
  "review_items": [],
  "errors": [],
  "model_name": "microsoft/dit-large-finetuned-rvlcdip",
  "supported_labels": []
}
```

## Evaluation

Run a reproducible evaluation on a limited slice:

```bash
python scripts/evaluate_rvl_cdip.py --split validation --max-samples 500 --output-dir outputs/eval
```

For a full validation run, omit `--max-samples`. Full RVL-CDIP evaluation is compute and network heavy.

The script writes:

- `metrics.json`
- `classification_report.csv`
- `hard_cases.csv`
- `confusion_matrix.png`

## Important Dataset Limits

RVL-CDIP has 16 official labels: `letter`, `form`, `email`, `handwritten`, `advertisement`, `scientific report`, `scientific publication`, `specification`, `file folder`, `news article`, `budget`, `invoice`, `presentation`, `questionnaire`, `resume`, and `memo`.

It does not include native `receipt`, `tax form`, `bank statement`, or `financial report` labels. The prototype therefore does not pretend to classify those directly; it routes them to nearby RVL-CDIP classes and flags risky cases for human review.

See [docs/model_report.md](docs/model_report.md) for the use cases, likely misses, and accuracy strategy.

