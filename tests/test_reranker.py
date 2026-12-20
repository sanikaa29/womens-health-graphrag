from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
import torch

from backend.config import Settings
from backend.retrieval import reranker as reranker_module
from backend.retrieval.reranker import RERANK_MAX_LENGTH, MedCPTReranker


class FakeBatch:
    def __init__(self, values: list[float]) -> None:
        self.values = values
        self.device = "cpu"

    def to(self, device: str) -> "FakeBatch":
        self.device = device
        return self


class FakeTokenizer:
    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []

    def __call__(self, first: list[str], second: list[str], **kwargs: Any) -> Any:
        self.calls.append({"first": first, "second": second, **kwargs})
        return {"input_ids": FakeBatch([float(len(text)) for text in second])}


class FakeModel:
    """Scores each document by its length minus 20, so some logits are negative."""

    def __init__(self, oom_above: int | None = None) -> None:
        self.oom_above = oom_above
        self.batches: list[int] = []
        self.device: str | None = None
        self.evaluating = False

    def to(self, device: str) -> "FakeModel":
        self.device = device
        return self

    def eval(self) -> "FakeModel":
        self.evaluating = True
        return self

    def __call__(self, input_ids: FakeBatch) -> SimpleNamespace:
        size = len(input_ids.values)
        if self.oom_above is not None and size > self.oom_above:
            raise torch.OutOfMemoryError("MPS backend out of memory")
        assert not torch.is_grad_enabled()
        self.batches.append(size)
        logits = torch.tensor(input_ids.values, dtype=torch.float16)[:, None] - 20
        return SimpleNamespace(logits=logits)


class FakeLoader:
    def __init__(self, **model_options: Any) -> None:
        self.model_options = model_options
        self.loaded: list[tuple[str, str | None]] = []
        self.tokenizer = FakeTokenizer()
        self.model = FakeModel(**model_options)

    def __call__(self, model_name: str, revision: str | None) -> tuple[Any, Any]:
        self.loaded.append((model_name, revision))
        return self.tokenizer, self.model


def make_reranker(loader: FakeLoader, batch_size: int = 4) -> MedCPTReranker:
    return MedCPTReranker(
        model="test/cross", revision="c1", device="cpu", batch_size=batch_size, loader=loader
    )


def documents(count: int) -> list[tuple[str, str]]:
    return [(f"T{i}", "x" * i) for i in range(count)]


def test_scores_question_against_title_and_text() -> None:
    loader = FakeLoader()

    make_reranker(loader).score("metformin?", [("Metformin in PCOS", "It lowered HOMA-IR.")])

    call = loader.tokenizer.calls[0]
    assert call["first"] == ["metformin?"]
    assert call["second"] == ["Metformin in PCOS It lowered HOMA-IR."]
    assert call["max_length"] == RERANK_MAX_LENGTH
    assert call["truncation"] is True
    assert call["padding"] is True


def test_returns_one_raw_logit_per_document_in_batches() -> None:
    loader = FakeLoader()

    scores = make_reranker(loader, batch_size=4).score("q", documents(10))

    assert scores.shape == (10,)
    assert scores.dtype == np.float32
    assert scores.tolist() == [len(f"T{i} ") + i - 20 for i in range(10)]
    assert scores.min() < 0
    assert loader.model.batches == [4, 4, 2]


def test_model_loads_lazily_once_in_eval_mode() -> None:
    loader = FakeLoader()
    reranker = make_reranker(loader)
    assert loader.loaded == []

    reranker.score("q", documents(2))
    reranker.score("q", documents(2))

    assert loader.loaded == [("test/cross", "c1")]
    assert loader.model.evaluating
    assert loader.model.device == "cpu"
    assert (reranker.model_name, reranker.revision) == ("test/cross", "c1")


def test_out_of_memory_halves_the_batch() -> None:
    loader = FakeLoader(oom_above=2)
    reranker = make_reranker(loader, batch_size=8)

    scores = reranker.score("q", documents(5))

    assert scores.shape == (5,)
    assert loader.model.batches == [2, 2, 1]
    assert reranker.batch_size == 2


def test_no_documents() -> None:
    loader = FakeLoader()
    scores = make_reranker(loader).score("q", [])
    assert scores.shape == (0,)
    assert loader.loaded == []


def test_from_settings(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: False)
    settings = Settings(
        _env_file=None, reranker_model="test/cross", embedding_device="auto", embedding_batch_size=5
    )

    reranker = MedCPTReranker.from_settings(settings, revision="c9", loader=FakeLoader())

    assert (reranker.model_name, reranker.revision) == ("test/cross", "c9")
    assert (reranker.device, reranker.batch_size) == ("cpu", 5)


@pytest.mark.parametrize("local_files_only", [False, True])
def test_load_cross_encoder_uses_a_classification_head(
    monkeypatch: pytest.MonkeyPatch, local_files_only: bool
) -> None:
    loaded: list[tuple[str, str, dict[str, Any]]] = []

    def fake_class(kind: str) -> Any:
        def from_pretrained(name: str, **options: Any) -> str:
            loaded.append((kind, name, options))
            return kind

        return SimpleNamespace(from_pretrained=from_pretrained)

    monkeypatch.setattr("transformers.AutoTokenizer", fake_class("tokenizer"))
    monkeypatch.setattr("transformers.AutoModelForSequenceClassification", fake_class("classifier"))

    loaded_pair = reranker_module.load_cross_encoder(
        "test/cross", "c1", local_files_only=local_files_only
    )

    assert loaded_pair == ("tokenizer", "classifier")
    options = {"revision": "c1", "local_files_only": local_files_only}
    assert loaded == [("tokenizer", "test/cross", options), ("classifier", "test/cross", options)]
