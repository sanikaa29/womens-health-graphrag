from typing import Any

import numpy as np
import pytest
import torch

from backend.config import Settings
from backend.retrieval import encoders
from backend.retrieval.encoders import (
    ARTICLE_MAX_LENGTH,
    EMBEDDING_DIMENSION,
    QUERY_MAX_LENGTH,
    MedCPTEncoder,
    resolve_device,
)


class FakeBatch:
    """Stands in for a tensor dict entry; moving it to a device is recorded, not performed."""

    def __init__(self, values: list[float]) -> None:
        self.values = values
        self.device = "cpu"

    def to(self, device: str) -> "FakeBatch":
        self.device = device
        return self


class FakeTokenizer:
    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []

    def __call__(self, first: list[str], second: list[str] | None = None, **kwargs: Any) -> Any:
        self.calls.append({"first": first, "second": second, **kwargs})
        texts = [a + (b or "") for a, b in zip(first, second or [None] * len(first), strict=True)]
        return {"input_ids": FakeBatch([float(len(text)) for text in texts])}


class FakeOutput:
    def __init__(self, last_hidden_state: torch.Tensor) -> None:
        self.last_hidden_state = last_hidden_state


class FakeModel:
    """Puts each input's length in its [CLS] position and -1 everywhere else."""

    def __init__(
        self,
        oom_above: int | None = None,
        error: Exception | None = None,
        fail_once: Exception | None = None,
    ) -> None:
        self.oom_above = oom_above
        self.error = error
        self.fail_once = fail_once
        self.batches: list[int] = []
        self.device: str | None = None
        self.evaluating = False

    def to(self, device: str) -> "FakeModel":
        self.device = device
        return self

    def eval(self) -> "FakeModel":
        self.evaluating = True
        return self

    def __call__(self, input_ids: FakeBatch) -> FakeOutput:
        size = len(input_ids.values)
        if self.error is not None:
            raise self.error
        if self.fail_once is not None:
            error, self.fail_once = self.fail_once, None
            raise error
        if self.oom_above is not None and size > self.oom_above:
            raise torch.OutOfMemoryError("MPS backend out of memory")
        assert not torch.is_grad_enabled()
        self.batches.append(size)
        state = -torch.ones(size, 3, EMBEDDING_DIMENSION, dtype=torch.float16)
        state[:, 0, :] = torch.tensor(input_ids.values, dtype=torch.float16)[:, None]
        return FakeOutput(state)


class FakeLoader:
    def __init__(self, **model_options: Any) -> None:
        self.model_options = model_options
        self.loaded: list[tuple[str, str | None]] = []
        self.tokenizers: dict[str, FakeTokenizer] = {}
        self.models: dict[str, FakeModel] = {}

    def __call__(self, model_name: str, revision: str | None) -> tuple[Any, Any]:
        self.loaded.append((model_name, revision))
        self.tokenizers[model_name] = FakeTokenizer()
        self.models[model_name] = FakeModel(**self.model_options)
        return self.tokenizers[model_name], self.models[model_name]


def make_encoder(loader: FakeLoader, batch_size: int = 4, device: str = "cpu") -> MedCPTEncoder:
    return MedCPTEncoder(
        article_model="test/article",
        query_model="test/query",
        article_revision="a1",
        query_revision="q1",
        device=device,
        batch_size=batch_size,
        loader=loader,
    )


def pairs(count: int) -> list[tuple[str, str]]:
    return [(f"T{i}", "x" * i) for i in range(count)]


def test_articles_are_encoded_as_title_text_pairs_in_batches() -> None:
    loader = FakeLoader()
    encoder = make_encoder(loader, batch_size=4)

    embeddings = encoder.encode_articles(pairs(10))

    assert embeddings.shape == (10, EMBEDDING_DIMENSION)
    assert embeddings.dtype == np.float32
    expected = [len(f"T{i}") + i for i in range(10)]
    assert embeddings[:, 0].tolist() == expected
    assert np.all(embeddings == embeddings[:, :1])
    assert loader.models["test/article"].batches == [4, 4, 2]

    call = loader.tokenizers["test/article"].calls[0]
    assert call["first"] == ["T0", "T1", "T2", "T3"]
    assert call["second"] == ["", "x", "xx", "xxx"]
    assert call["max_length"] == ARTICLE_MAX_LENGTH
    assert call["truncation"] is True
    assert call["padding"] is True


def test_queries_use_the_query_model_and_64_tokens() -> None:
    loader = FakeLoader()
    encoder = make_encoder(loader)

    embeddings = encoder.encode_queries(["metformin", "pcos"])

    assert embeddings[:, 0].tolist() == [9.0, 4.0]
    call = loader.tokenizers["test/query"].calls[0]
    assert call["first"] == ["metformin", "pcos"]
    assert call["second"] is None
    assert call["max_length"] == QUERY_MAX_LENGTH
    assert loader.loaded == [("test/query", "q1")]


def test_embeddings_are_not_normalized() -> None:
    embeddings = make_encoder(FakeLoader()).encode_queries(["a much longer query"])
    assert np.linalg.norm(embeddings[0]) == pytest.approx(19 * np.sqrt(EMBEDDING_DIMENSION))


def test_models_load_lazily_once_in_eval_mode_on_the_device() -> None:
    loader = FakeLoader()
    encoder = make_encoder(loader)
    assert loader.loaded == []

    encoder.encode_articles(pairs(3))
    encoder.encode_articles(pairs(3))
    encoder.encode_queries(["q"])

    assert loader.loaded == [("test/article", "a1"), ("test/query", "q1")]
    for model in loader.models.values():
        assert model.evaluating
        assert model.device == "cpu"


def test_out_of_memory_halves_the_batch_and_keeps_it(caplog: pytest.LogCaptureFixture) -> None:
    loader = FakeLoader(oom_above=3)
    encoder = make_encoder(loader, batch_size=16)

    embeddings = encoder.encode_articles(pairs(10))

    assert embeddings[:, 0].tolist() == [len(f"T{i}") + i for i in range(10)]
    assert loader.models["test/article"].batches == [2, 2, 2, 2, 2]
    assert encoder.batch_size == 2
    assert "retrying with batch size 8" in caplog.text
    assert "retrying with batch size 2" in caplog.text


def test_runtime_out_of_memory_message_also_halves() -> None:
    loader = FakeLoader(fail_once=RuntimeError("MPS backend out of memory (MPS allocated: 9 GB)"))
    encoder = make_encoder(loader, batch_size=4)

    embeddings = encoder.encode_queries(["a", "b", "c", "d"])

    assert embeddings.shape == (4, EMBEDDING_DIMENSION)
    assert encoder.batch_size == 2
    assert loader.models["test/query"].batches == [2, 2]


def test_out_of_memory_at_batch_size_one_is_raised() -> None:
    encoder = make_encoder(FakeLoader(oom_above=0), batch_size=4)
    with pytest.raises(torch.OutOfMemoryError):
        encoder.encode_articles(pairs(2))
    assert encoder.batch_size == 1


def test_other_runtime_errors_are_raised_unchanged() -> None:
    encoder = make_encoder(FakeLoader(error=RuntimeError("shape mismatch")), batch_size=4)
    with pytest.raises(RuntimeError, match="shape mismatch"):
        encoder.encode_articles(pairs(2))
    assert encoder.batch_size == 4


def test_mps_cache_is_released_on_out_of_memory(monkeypatch: pytest.MonkeyPatch) -> None:
    released = []
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: True)
    monkeypatch.setattr(torch.mps, "empty_cache", lambda: released.append(True))
    encoder = make_encoder(FakeLoader(oom_above=1), batch_size=2, device="mps")

    encoder.encode_articles(pairs(2))

    assert released == [True]


def test_empty_input() -> None:
    loader = FakeLoader()
    embeddings = make_encoder(loader).encode_articles([])
    assert embeddings.shape == (0, EMBEDDING_DIMENSION)
    assert loader.loaded == []


def test_invalid_batch_size() -> None:
    with pytest.raises(ValueError, match="batch_size"):
        make_encoder(FakeLoader(), batch_size=0)


@pytest.mark.parametrize(
    ("setting", "available", "device"),
    [("auto", True, "mps"), ("auto", False, "cpu"), ("cpu", True, "cpu"), ("mps", True, "mps")],
)
def test_resolve_device(
    monkeypatch: pytest.MonkeyPatch, setting: str, available: bool, device: str
) -> None:
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: available)
    assert resolve_device(setting) == device


def test_mps_requested_but_unavailable(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: False)
    with pytest.raises(ValueError, match="MPS is not available"):
        resolve_device("mps")


def test_from_settings(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: False)
    settings = Settings(
        _env_file=None,
        article_encoder_model="test/article",
        query_encoder_model="test/query",
        embedding_device="auto",
        embedding_batch_size=7,
    )
    loader = FakeLoader()

    encoder = MedCPTEncoder.from_settings(
        settings, article_revision="a9", query_revision="q9", loader=loader
    )
    encoder.encode_articles(pairs(1))

    assert (encoder.device, encoder.batch_size) == ("cpu", 7)
    assert loader.loaded == [("test/article", "a9")]


def test_model_revision_uses_the_hub(monkeypatch: pytest.MonkeyPatch) -> None:
    class FakeApi:
        def model_info(self, model_name: str) -> Any:
            assert model_name == "test/article"
            return type("Info", (), {"sha": "abc123"})()

    monkeypatch.setattr("huggingface_hub.HfApi", FakeApi)
    assert encoders.model_revision("test/article") == "abc123"
