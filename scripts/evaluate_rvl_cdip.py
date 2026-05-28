from __future__ import annotations

import argparse
import csv
import json
from itertools import islice
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.classifier import DocumentClassifier
from app.config import RVL_LABELS


FINANCE_FOCUS_LABELS = {
    "invoice",
    "budget",
    "form",
    "memo",
    "presentation",
    "scientific report",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate DiT RVL-CDIP classifier.")
    parser.add_argument("--split", default="validation", choices=["train", "validation", "test"])
    parser.add_argument("--max-samples", type=int, default=500)
    parser.add_argument("--output-dir", default="outputs/eval")
    parser.add_argument("--model-name", default=None)
    parser.add_argument("--streaming", action="store_true")
    return parser.parse_args()


def label_name(value) -> str:
    if isinstance(value, int):
        return RVL_LABELS[value]
    return str(value).lower()


def main() -> None:
    args = parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    try:
        from datasets import load_dataset
        import pandas as pd
        from sklearn.metrics import (
            accuracy_score,
            classification_report,
            confusion_matrix,
            f1_score,
        )
        import matplotlib.pyplot as plt
        from tqdm import tqdm
    except ImportError as exc:
        raise SystemExit(f"Missing evaluation dependency: {exc}. Install requirements.txt first.")

    dataset = load_dataset(
        "aharley/rvl_cdip",
        split=args.split,
        streaming=args.streaming,
    )
    if args.max_samples:
        rows = islice(dataset, args.max_samples)
        total = args.max_samples
    else:
        rows = iter(dataset)
        total = None

    classifier = DocumentClassifier(model_name=args.model_name)
    y_true: list[str] = []
    y_pred: list[str] = []
    hard_cases: list[dict] = []

    for index, row in enumerate(tqdm(rows, total=total), start=1):
        truth = label_name(row["label"])
        prediction = classifier.predict_image(row["image"])
        predicted = prediction["predicted_label"]
        y_true.append(truth)
        y_pred.append(predicted)

        if truth != predicted or prediction["review_required"]:
            hard_cases.append(
                {
                    "index": index,
                    "truth": truth,
                    "prediction": predicted,
                    "confidence": prediction["confidence"],
                    "finance_status": prediction["finance_status"],
                    "review_required": prediction["review_required"],
                    "review_reason": "; ".join(prediction["review_reason"]),
                    "top_k": "; ".join(
                        f"{item['label']}:{item['score']:.4f}" for item in prediction["top_k"]
                    ),
                }
            )

    labels_present = [label for label in RVL_LABELS if label in set(y_true + y_pred)]
    report = classification_report(
        y_true,
        y_pred,
        labels=labels_present,
        output_dict=True,
        zero_division=0,
    )
    metrics = {
        "split": args.split,
        "max_samples": args.max_samples,
        "model_name": classifier.model_name,
        "accuracy": accuracy_score(y_true, y_pred),
        "macro_f1": f1_score(y_true, y_pred, average="macro", zero_division=0),
        "weighted_f1": f1_score(y_true, y_pred, average="weighted", zero_division=0),
        "finance_focus": {
            label: report.get(label, {})
            for label in FINANCE_FOCUS_LABELS
            if label in report
        },
    }

    (output_dir / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    pd.DataFrame(report).transpose().to_csv(output_dir / "classification_report.csv")

    with (output_dir / "hard_cases.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "index",
                "truth",
                "prediction",
                "confidence",
                "finance_status",
                "review_required",
                "review_reason",
                "top_k",
            ],
        )
        writer.writeheader()
        writer.writerows(hard_cases)

    matrix = confusion_matrix(y_true, y_pred, labels=labels_present)
    fig, ax = plt.subplots(figsize=(12, 10))
    image = ax.imshow(matrix, cmap="Blues")
    fig.colorbar(image, ax=ax)
    ax.set_xticks(range(len(labels_present)))
    ax.set_yticks(range(len(labels_present)))
    ax.set_xticklabels(labels_present, rotation=45, ha="right")
    ax.set_yticklabels(labels_present)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title("RVL-CDIP Confusion Matrix")
    fig.tight_layout()
    fig.savefig(output_dir / "confusion_matrix.png", dpi=160)

    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()

