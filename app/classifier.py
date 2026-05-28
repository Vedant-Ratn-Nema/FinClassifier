from __future__ import annotations

from typing import Any

from .config import DEFAULT_THRESHOLDS, RVL_LABELS, get_device, get_model_name
from .finance_rules import route_financial


class ModelLoadError(RuntimeError):
    pass


class DocumentClassifier:
    def __init__(
        self,
        model_name: str | None = None,
        device: str | None = None,
        top_k: int = DEFAULT_THRESHOLDS.top_k,
    ) -> None:
        self.model_name = model_name or get_model_name()
        self.device_name = device or get_device()
        self.top_k = top_k
        self._processor: Any | None = None
        self._model: Any | None = None
        self._torch: Any | None = None
        self._device: str | None = None

    @property
    def supported_labels(self) -> list[str]:
        return RVL_LABELS

    def _resolve_device(self, torch: Any) -> str:
        if self.device_name and self.device_name != "auto":
            return self.device_name
        if torch.cuda.is_available():
            return "cuda"
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return "mps"
        return "cpu"

    def _load(self) -> None:
        if self._model is not None and self._processor is not None:
            return

        try:
            import torch
            from transformers import AutoImageProcessor, AutoModelForImageClassification
        except ImportError as exc:
            raise ModelLoadError(
                "Missing ML dependencies. Install requirements.txt before running inference."
            ) from exc

        try:
            processor = AutoImageProcessor.from_pretrained(self.model_name)
            model = AutoModelForImageClassification.from_pretrained(self.model_name)
        except Exception as exc:
            raise ModelLoadError(
                f"Could not load model '{self.model_name}'. Check network access or local cache."
            ) from exc

        device = self._resolve_device(torch)
        model.to(device)
        model.eval()

        self._torch = torch
        self._processor = processor
        self._model = model
        self._device = device

    def predict_image(self, image: Any) -> dict:
        self._load()
        assert self._torch is not None
        assert self._processor is not None
        assert self._model is not None
        assert self._device is not None

        if hasattr(image, "convert"):
            image = image.convert("RGB")

        inputs = self._processor(images=image, return_tensors="pt")
        inputs = {key: value.to(self._device) for key, value in inputs.items()}

        with self._torch.no_grad():
            outputs = self._model(**inputs)
            probabilities = self._torch.nn.functional.softmax(outputs.logits, dim=-1)[0]

        limit = min(self.top_k, probabilities.shape[-1])
        top_scores, top_indices = self._torch.topk(probabilities, k=limit)
        id2label = getattr(self._model.config, "id2label", {}) or {}
        top_k = []

        for score, index in zip(top_scores.tolist(), top_indices.tolist()):
            label = id2label.get(index, id2label.get(str(index), RVL_LABELS[index]))
            top_k.append({"label": str(label).lower(), "score": round(float(score), 6)})

        decision = route_financial(top_k)
        return {
            "predicted_label": top_k[0]["label"] if top_k else None,
            "confidence": top_k[0]["score"] if top_k else 0.0,
            "top_k": top_k,
            **decision.to_dict(),
            "model_name": self.model_name,
            "supported_labels": self.supported_labels,
        }


class HeuristicDemoClassifier(DocumentClassifier):
    """Small deterministic classifier for tests and offline UI smoke checks."""

    def __init__(self) -> None:
        super().__init__(model_name="heuristic-demo")

    def predict_image(self, image: Any) -> dict:
        width, height = getattr(image, "size", (1000, 1400))
        aspect = width / max(height, 1)
        if aspect < 0.75:
            top_k = [
                {"label": "invoice", "score": 0.71},
                {"label": "form", "score": 0.17},
                {"label": "memo", "score": 0.04},
                {"label": "budget", "score": 0.03},
                {"label": "letter", "score": 0.02},
            ]
        else:
            top_k = [
                {"label": "budget", "score": 0.58},
                {"label": "presentation", "score": 0.23},
                {"label": "scientific report", "score": 0.08},
                {"label": "form", "score": 0.06},
                {"label": "invoice", "score": 0.03},
            ]

        decision = route_financial(top_k)
        return {
            "predicted_label": top_k[0]["label"],
            "confidence": top_k[0]["score"],
            "top_k": top_k,
            **decision.to_dict(),
            "model_name": self.model_name,
            "supported_labels": self.supported_labels,
        }

