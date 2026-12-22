from __future__ import annotations

from typing import Any

from runner.predict import load_inference_bundle, predict_batch


class ClassifierService:
    """Lazy singleton wrapper around the BERT classifier for HTTP serving."""

    def __init__(self) -> None:
        self.model = None
        self.tokenizer = None
        self.device = None
        self.id2label: dict[int, str] | None = None

    @property
    def is_loaded(self) -> bool:
        return self.model is not None and self.tokenizer is not None and self.id2label is not None

    def load(self) -> None:
        if self.is_loaded:
            return
        self.model, self.tokenizer, self.device, self.id2label = load_inference_bundle()

    def predict(self, text: str, top_k: int = 3) -> dict[str, Any]:
        return self.predict_batch([text], top_k=top_k)[0]

    def predict_batch(self, texts: list[str], top_k: int = 3) -> list[dict[str, Any]]:
        if not self.is_loaded:
            self.load()
        return predict_batch(
            texts,
            self.model,
            self.tokenizer,
            self.device,
            self.id2label,
            top_k=top_k,
        )


classifier_service = ClassifierService()
