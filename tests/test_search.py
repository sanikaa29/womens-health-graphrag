from typing import Any

import pytest

from backend.config import Settings
from backend.retrieval.encoders import ModelNotCachedError
from backend.retrieval.retriever import (
    RetrievalFilters,
    RetrievalResult,
    RetrievalTimings,
    RetrievedChunk,
    RetrieverError,
)
from backend.retrieval.vector_index import VectorIndexError
from scripts import search

TIMINGS = RetrievalTimings(
    encode_ms=5, vector_search_ms=280, chunk_lookup_ms=3, rerank_ms=1900, total_ms=2190
)


def retrieved(
    rank: int, score: float | None, *, low: bool = False, **fields: Any
) -> RetrievedChunk:
    values: dict[str, Any] = {
        "chunk_id": f"{rank}:abstract:0",
        "pmid": str(1000 + rank),
        "title": f"Paper {rank}",
        "year": 2020 + rank,
        "journal": "Journal",
        "study_type": "Meta-Analysis",
        "evidence_weight": 1.0,
        "section": "abstract",
        "text": "Text",
        "vector_score": 60.0 + rank,
        "rerank_score": score,
        "rank": rank,
        "low_relevance": low,
    }
    values.update(fields)
    return RetrievedChunk(**values)


def result(chunks: list[RetrievedChunk], **fields: Any) -> RetrievalResult:
    values: dict[str, Any] = {
        "question": "Does metformin help?",
        "condition": "pcos",
        "chunks": chunks,
        "candidates": 50,
        "reranked": True,
        "min_score": 2.0,
        "insufficient_evidence": False,
        "reranker_revision": "abc123",
        "timings": TIMINGS,
    }
    values.update(fields)
    return RetrievalResult(**values)


class FakeRetriever:
    def __init__(self, answer: RetrievalResult | Exception) -> None:
        self.answer = answer
        self.calls: list[dict[str, Any]] = []
        self.closed = False

    def __enter__(self) -> "FakeRetriever":
        return self

    def __exit__(self, *_: object) -> None:
        self.closed = True

    def retrieve(self, question: str, condition: str, **kwargs: Any) -> RetrievalResult:
        self.calls.append({"question": question, "condition": condition, **kwargs})
        if isinstance(self.answer, Exception):
            raise self.answer
        return self.answer


@pytest.fixture
def fake(monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    state: dict[str, Any] = {"answer": result([retrieved(1, 15.5), retrieved(2, 14.25)])}

    def make_retriever(settings: Settings, rerank: bool) -> FakeRetriever:
        state["rerank"] = rerank
        state["retriever"] = FakeRetriever(state["answer"])
        return state["retriever"]

    monkeypatch.setattr(search, "get_settings", lambda: Settings(_env_file=None))
    monkeypatch.setattr(search, "make_retriever", make_retriever)
    return state


def test_prints_results_and_timings(
    fake: dict[str, Any], capsys: pytest.CaptureFixture[str]
) -> None:
    assert search.main(["Does metformin help?"]) == 0

    out = capsys.readouterr().out
    assert "Q: Does metformin help?" in out
    assert "   1    15.50    61.00  1001      2021  Meta-Analysis" in out
    assert "Paper 2" in out
    assert "50 candidates; encode 5 ms, vector search 280 ms" in out
    assert "re-rank 1900 ms, total 2190 ms" in out
    assert "re-ranker revision abc123" in out
    assert "Insufficient evidence" not in out
    assert fake["retriever"].closed


def test_default_arguments(fake: dict[str, Any]) -> None:
    search.main(["q"])

    call = fake["retriever"].calls[0]
    assert (call["question"], call["condition"]) == ("q", "pcos")
    assert (call["top_k"], call["top_n"], call["rerank"]) == (50, 8, True)
    assert call["filters"] == RetrievalFilters()
    assert fake["rerank"] is True


def test_options_are_passed_through(fake: dict[str, Any]) -> None:
    search.main(
        [
            "q",
            "--top",
            "3",
            "--top-k",
            "20",
            "--no-rerank",
            "--year-from",
            "2018",
            "--year-to",
            "2024",
            "--study-type",
            "RCT",
            "--study-type",
            "Meta-Analysis",
        ]
    )

    call = fake["retriever"].calls[0]
    assert (call["top_k"], call["top_n"], call["rerank"]) == (20, 3, False)
    assert call["filters"] == RetrievalFilters(
        year_from=2018, year_to=2024, study_types=["RCT", "Meta-Analysis"]
    )
    assert fake["rerank"] is False


def test_low_relevance_and_insufficient_evidence(
    fake: dict[str, Any], capsys: pytest.CaptureFixture[str]
) -> None:
    fake["answer"] = result(
        [retrieved(1, 3.0), retrieved(2, -9.5, low=True)], insufficient_evidence=True
    )

    search.main(["q"])

    out = capsys.readouterr().out
    assert "Paper 2  [low relevance]" in out
    assert "Paper 1  [low relevance]" not in out
    assert "Insufficient evidence: fewer than 2 results score at least 2" in out


def test_without_rerank_scores_show_a_dash(
    fake: dict[str, Any], capsys: pytest.CaptureFixture[str]
) -> None:
    fake["answer"] = result(
        [retrieved(1, None)], reranked=False, insufficient_evidence=None, reranker_revision=None
    )

    search.main(["q", "--no-rerank"])

    out = capsys.readouterr().out
    assert "   1        -    61.00" in out
    assert "revision" not in out


def test_no_results(fake: dict[str, Any], capsys: pytest.CaptureFixture[str]) -> None:
    fake["answer"] = result([], candidates=0, insufficient_evidence=True)
    search.main(["q"])
    assert "no results" in capsys.readouterr().out


def test_long_titles_are_shortened() -> None:
    text = search.format_result(result([retrieved(1, 15.0, title="x" * 200)]))
    assert "x" * (search.TITLE_WIDTH - 3) + "..." in text
    assert "x" * search.TITLE_WIDTH not in text


def test_year_range_in_wrong_order(fake: dict[str, Any]) -> None:
    with pytest.raises(SystemExit, match="year_from must not be later than year_to"):
        search.main(["q", "--year-from", "2024", "--year-to", "2020"])


@pytest.mark.parametrize(
    "error",
    [
        RetrieverError("run make index first"),
        VectorIndexError("Pinecone query timed out 5 times"),
        ModelNotCachedError("test/cross is not in the local Hugging Face cache"),
        ValueError("question must not be empty"),
    ],
)
def test_errors_become_messages(fake: dict[str, Any], error: Exception) -> None:
    fake["answer"] = error
    with pytest.raises(SystemExit, match=str(error)):
        search.main(["q"])
