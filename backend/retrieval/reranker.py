from collections.abc import Sequence
from typing import Any

import numpy as np
import torch

from backend.config import Settings
from backend.retrieval.encoders import BatchRunner, DeviceSetting, LazyModel, ModelLoader

RERANK_MAX_LENGTH = 512


def load_cross_encoder(
    model_name: str, revision: str | None, *, local_files_only: bool = False
) -> tuple[Any, Any]:
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    options = {"revision": revision, "local_files_only": local_files_only}
    tokenizer = AutoTokenizer.from_pretrained(model_name, **options)
    model = AutoModelForSequenceClassification.from_pretrained(model_name, **options)
    return tokenizer, model


class MedCPTReranker:
    """MedCPT cross-encoder. Scores are the raw relevance logits: higher means more relevant,
    and they are comparable across questions, which is what a fixed threshold relies on."""

    def __init__(
        self,
        *,
        model: str,
        revision: str | None = None,
        device: DeviceSetting = "auto",
        batch_size: int = 32,
        loader: ModelLoader = load_cross_encoder,
    ) -> None:
        self._runner = BatchRunner(device, batch_size)
        self._model = LazyModel(model, revision, loader)

    @property
    def model_name(self) -> str:
        return self._model.model_name

    @property
    def revision(self) -> str | None:
        return self._model.revision

    @property
    def device(self) -> str:
        return self._runner.device

    @property
    def batch_size(self) -> int:
        return self._runner.batch_size

    @classmethod
    def from_settings(
        cls,
        settings: Settings,
        *,
        revision: str | None = None,
        device: DeviceSetting | None = None,
        loader: ModelLoader = load_cross_encoder,
    ) -> "MedCPTReranker":
        return cls(
            model=settings.reranker_model,
            revision=revision,
            device=device or settings.embedding_device,
            batch_size=settings.embedding_batch_size,
            loader=loader,
        )

    def score(self, question: str, documents: Sequence[tuple[str, str]]) -> np.ndarray:
        """Scores (title, text) documents against the question, one logit per document."""

        def forward(batch: Sequence[tuple[str, str]]) -> np.ndarray:
            tokenizer, model = self._model.load(self.device)
            encoded = tokenizer(
                [question] * len(batch),
                [f"{title} {text}" for title, text in batch],
                truncation=True,
                padding=True,
                max_length=RERANK_MAX_LENGTH,
                return_tensors="pt",
            )
            encoded = {key: value.to(self.device) for key, value in encoded.items()}
            with torch.inference_mode():
                logits = model(**encoded).logits[:, 0]
            return logits.float().cpu().numpy()

        parts = self._runner.run(documents, forward, desc="re-ranking", unit="chunk")
        if not parts:
            return np.empty(0, dtype=np.float32)
        return np.concatenate(parts).astype(np.float32, copy=False)
