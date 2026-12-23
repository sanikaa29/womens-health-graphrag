import itertools
from collections.abc import Sequence
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
from pinecone import PineconeTimeoutError

from backend.config import Settings
from backend.retrieval import retriever as retriever_module
from backend.retrieval.chunk_store import ChunkStore, build_store
from backend.retrieval.embedding_manifest import MANIFEST_FILENAME, EmbeddingManifest
from backend.retrieval.encoders import ModelNotCachedError
from backend.retrieval.records import Chunk, Sentence, StoredPaper
from backend.retrieval.retriever import (
    RetrievalFilters,
    Retriever,
    RetrieverError,
    build_retriever,
    query_encoder_revision,
)
from backend.retrieval.vector_index import Vector, VectorIndex
from tests.fake_pinecone import FakeIndex, FakePinecone

# pmid: (year, study type)
PAPERS = {
    "10": (2024, "Meta-Analysis"),
    "20": (2019, "RCT"),
    "30": (2015, "Cohort"),
    "40": (2022, "Review"),
}
# chunk_id: (vector score, re-rank score). Vector and re-rank order deliberately disagree.
SCORES = {
    "10:abstract:0": (0.9, 1.0),
    "10:abstract:1": (0.5, 9.0),
    "20:abstract:0": (0.8, 3.0),
    "20:abstract:1": (0.7, 5.0),
    "30:abstract:0": (0.6, -4.0),
    "40:abstract:0": (0.4, 7.0),
}


def chunk_text(chunk_id: str) -> str:
    return f"Text of {chunk_id}"


def paper(pmid: str) -> StoredPaper:
    year, study_type = PAPERS[pmid]
    return StoredPaper(
        pmid=pmid,
        title=f"Title {pmid}",
        abstract="First sentence. Second sentence.",
        year=year,
        journal=f"Journal {pmid}",
        doi=None,
        pmcid=None,
        language="eng",
        authors=[],
        mesh=[],
        pub_types=[],
        study_type=study_type,
        evidence_weight=0.5,
        tier=None,
        condition="pcos",
    )


def sentence(pmid: str, position: int) -> Sentence:
    return Sentence(
        sentence_id=f"{pmid}:s{position}",
        pmid=pmid,
        section=None,
        position=position,
        start_char=0,
        end_char=1,
        text="S",
    )


def chunk(chunk_id: str) -> Chunk:
    pmid, section, position = chunk_id.split(":")
    return Chunk(
        chunk_id=chunk_id,
        pmid=pmid,
        section=section,
        position=int(position),
        title=f"Title {pmid}",
        text=chunk_text(chunk_id),
        token_count=5,
        first_sentence=int(position),
        last_sentence=int(position),
    )


def metadata(chunk_id: str) -> dict[str, str | int]:
    pmid = chunk_id.split(":")[0]
    year, study_type = PAPERS.get(pmid, (2020, "RCT"))
    return {"pmid": pmid, "year": year, "study_type": study_type}


class FakeEncoder:
    def __init__(self) -> None:
        self.calls: list[list[str]] = []

    def encode_queries(self, queries: Sequence[str]) -> np.ndarray:
        self.calls.append(list(queries))
        return np.array([[1.0, 0.0]] * len(queries), dtype=np.float32)


class FakeReranker:
    revision = "r1"

    def __init__(self) -> None:
        self.calls: list[tuple[str, list[tuple[str, str]]]] = []

    def score(self, question: str, documents: Sequence[tuple[str, str]]) -> np.ndarray:
        self.calls.append((question, list(documents)))
        by_text = {chunk_text(chunk_id): rerank for chunk_id, (_, rerank) in SCORES.items()}
        return np.array([by_text.get(text, 0.0) for _, text in documents], dtype=np.float32)


class Setup:
    def __init__(self, tmp_path: Path) -> None:
        self.store_path = tmp_path / "store.sqlite"
        build_store(
            self.store_path,
            papers=[paper(pmid) for pmid in PAPERS],
            sentences=[sentence(pmid, position) for pmid in PAPERS for position in (0, 1)],
            chunks=[chunk(chunk_id) for chunk_id in SCORES],
            entities=[],
            relations=[],
            info={},
        )
        self.data = FakeIndex()
        self.client = FakePinecone(existing={"test": (2, "dotproduct")}, index=self.data)
        self.add_vectors({chunk_id: vector for chunk_id, (vector, _) in SCORES.items()})
        self.encoder = FakeEncoder()
        self.reranker = FakeReranker()
        self.indexes_made: list[str] = []
        self.stores: list[ChunkStore] = []

    def add_vectors(self, scores: dict[str, float]) -> None:
        index = VectorIndex(self.client, "test", "pcos", dimension=2)
        index.upsert(
            [
                Vector(id=chunk_id, values=[score, 0.0], metadata=metadata(chunk_id))
                for chunk_id, score in scores.items()
            ]
        )

    def index_for(self, namespace: str) -> VectorIndex:
        self.indexes_made.append(namespace)
        return VectorIndex(self.client, "test", namespace, dimension=2, sleep=lambda _: None)

    def store_for(self, condition: str) -> ChunkStore:
        store = ChunkStore(self.store_path)
        self.stores.append(store)
        return store

    def retriever(self, min_score: float = 0.0, **kwargs: object) -> Retriever:
        options: dict[str, object] = {
            "encoder": self.encoder,
            "reranker": self.reranker,
            "index_for": self.index_for,
            "store_for": self.store_for,
            "min_score": min_score,
        }
        options.update(kwargs)
        return Retriever(**options)


@pytest.fixture
def setup(tmp_path: Path) -> Setup:
    return Setup(tmp_path)


def test_results_are_ordered_by_rerank_score_with_one_chunk_per_paper(setup: Setup) -> None:
    result = setup.retriever().retrieve("metformin?", "pcos")

    assert [c.chunk_id for c in result.chunks] == [
        "10:abstract:1",
        "40:abstract:0",
        "20:abstract:1",
        "30:abstract:0",
    ]
    assert [c.rank for c in result.chunks] == [1, 2, 3, 4]
    assert [c.rerank_score for c in result.chunks] == [9.0, 7.0, 5.0, -4.0]
    assert result.candidates == 6
    assert result.reranked
    assert result.reranker_revision == "r1"


def test_result_counts_pinecone_retries_of_this_call_only(setup: Setup) -> None:
    retriever = setup.retriever()
    setup.data.failures["query"] = [PineconeTimeoutError("timed out")] * 2

    first = retriever.retrieve("metformin?", "pcos")
    second = retriever.retrieve("metformin?", "pcos")

    assert first.pinecone_retries == 2
    assert second.pinecone_retries == 0
    assert len(first.chunks) == 4


def test_retrieved_chunk_carries_paper_and_chunk_fields(setup: Setup) -> None:
    first = setup.retriever().retrieve("metformin?", "pcos").chunks[0]

    assert first.pmid == "10"
    assert first.title == "Title 10"
    assert (first.year, first.journal) == (2024, "Journal 10")
    assert (first.study_type, first.evidence_weight) == ("Meta-Analysis", 0.5)
    assert (first.section, first.text) == ("abstract", "Text of 10:abstract:1")
    assert first.vector_score == pytest.approx(0.5)


def test_reranker_scores_title_and_text_of_every_candidate(setup: Setup) -> None:
    setup.retriever().retrieve("  metformin?  ", "pcos")

    question, documents = setup.reranker.calls[0]
    assert question == "metformin?"
    assert setup.encoder.calls == [["metformin?"]]
    assert len(documents) == 6
    assert ("Title 10", "Text of 10:abstract:0") in documents


def test_top_k_and_top_n(setup: Setup) -> None:
    result = setup.retriever().retrieve("q", "pcos", top_k=3, top_n=1)

    assert setup.data.queries[-1]["top_k"] == 3
    assert result.candidates == 3
    assert len(setup.reranker.calls[0][1]) == 3
    assert [c.chunk_id for c in result.chunks] == ["20:abstract:1"]


def test_without_rerank_orders_by_vector_score(setup: Setup) -> None:
    result = setup.retriever().retrieve("q", "pcos", rerank=False)

    assert [c.chunk_id for c in result.chunks] == [
        "10:abstract:0",
        "20:abstract:0",
        "30:abstract:0",
        "40:abstract:0",
    ]
    assert all(c.rerank_score is None and not c.low_relevance for c in result.chunks)
    assert result.insufficient_evidence is None
    assert result.reranker_revision is None
    assert result.timings.rerank_ms == 0.0
    assert setup.reranker.calls == []


def test_retriever_without_reranker(setup: Setup) -> None:
    retriever = setup.retriever(reranker=None)
    assert len(retriever.retrieve("q", "pcos", rerank=False).chunks) == 4
    with pytest.raises(ValueError, match="no re-ranker"):
        retriever.retrieve("q", "pcos")


def test_chunks_below_min_score_are_flagged(setup: Setup) -> None:
    result = setup.retriever(min_score=4.0).retrieve("q", "pcos")

    assert [c.low_relevance for c in result.chunks] == [False, False, False, True]
    assert result.min_score == 4.0
    assert result.insufficient_evidence is False


@pytest.mark.parametrize(
    ("min_score", "insufficient"),
    [(7.0, False), (7.5, True), (10.0, True)],
)
def test_insufficient_evidence_needs_two_passing_chunks(
    setup: Setup, min_score: float, insufficient: bool
) -> None:
    result = setup.retriever(min_score=min_score).retrieve("q", "pcos")
    assert result.insufficient_evidence is insufficient


def test_no_matches_is_insufficient_evidence(setup: Setup) -> None:
    filters = RetrievalFilters(year_from=2030)
    result = setup.retriever().retrieve("q", "pcos", filters=filters)

    assert result.chunks == []
    assert result.candidates == 0
    assert result.insufficient_evidence is True


def test_filters_are_passed_to_pinecone(setup: Setup) -> None:
    filters = RetrievalFilters(year_from=2016, year_to=2023, study_types=["RCT", "Review"])

    result = setup.retriever().retrieve("q", "pcos", filters=filters)

    assert setup.data.queries[-1]["filter"] == {
        "year": {"$gte": 2016, "$lte": 2023},
        "study_type": {"$in": ["RCT", "Review"]},
    }
    assert [c.pmid for c in result.chunks] == ["40", "20"]


def test_no_filter_when_none_given(setup: Setup) -> None:
    setup.retriever().retrieve("q", "pcos", filters=RetrievalFilters())
    assert setup.data.queries[-1]["filter"] is None


def test_filter_years_must_be_in_order() -> None:
    with pytest.raises(ValueError, match="year_from"):
        RetrievalFilters(year_from=2024, year_to=2020)


def test_partial_year_range() -> None:
    assert RetrievalFilters(year_to=2020).to_pinecone() == {"year": {"$lte": 2020}}


def test_ids_missing_from_the_store_are_skipped(
    setup: Setup, caplog: pytest.LogCaptureFixture
) -> None:
    setup.add_vectors({"99:abstract:0": 2.0})

    result = setup.retriever().retrieve("q", "pcos")

    assert result.candidates == 7
    assert "99" not in [c.pmid for c in result.chunks]
    assert "99:abstract:0 is in the index but not in the store" in caplog.text


def test_timings_are_recorded(setup: Setup) -> None:
    ticks = itertools.chain([0.0, 0.010, 0.110, 0.115, 0.215, 0.216], itertools.repeat(1.0))
    result = setup.retriever(clock=lambda: next(ticks)).retrieve("q", "pcos")

    timings = result.timings
    assert timings.encode_ms == pytest.approx(10)
    assert timings.vector_search_ms == pytest.approx(100)
    assert timings.chunk_lookup_ms == pytest.approx(5)
    assert timings.rerank_ms == pytest.approx(100)
    assert timings.total_ms == pytest.approx(216)


@pytest.mark.parametrize(
    ("question", "top_k", "top_n", "message"),
    [(" ", 50, 8, "question"), ("q", 0, 8, "top_k"), ("q", 50, 0, "top_n")],
)
def test_invalid_arguments(
    setup: Setup, question: str, top_k: int, top_n: int, message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        setup.retriever().retrieve(question, "pcos", top_k=top_k, top_n=top_n)


def test_index_and_store_are_opened_once_and_closed(setup: Setup) -> None:
    with setup.retriever() as retriever:
        retriever.retrieve("q", "pcos")
        retriever.retrieve("q", "pcos")

    assert setup.indexes_made == ["pcos"]
    assert len(setup.stores) == 1
    with pytest.raises(Exception, match="closed"):
        setup.stores[0].get_paper("10")


def write_manifest(directory: Path, query_model: str, query_revision: str) -> None:
    directory.mkdir(parents=True)
    manifest = EmbeddingManifest(
        article_model="test/article",
        article_revision="a1",
        query_model=query_model,
        query_revision=query_revision,
        dimension=768,
        chunk_count=1,
        store_built_at="2026-01-01T00:00:00+00:00",
        device="cpu",
        batch_size=8,
        seconds=1.0,
    )
    (directory / MANIFEST_FILENAME).write_text(manifest.model_dump_json(), encoding="utf-8")


def test_query_encoder_revision_comes_from_the_manifest(tmp_path: Path) -> None:
    write_manifest(tmp_path / "pcos", "test/query", "q7")
    settings = Settings(_env_file=None, query_encoder_model="test/query")
    assert query_encoder_revision(settings, tmp_path) == "q7"


def test_query_encoder_revision_without_manifest(tmp_path: Path) -> None:
    with pytest.raises(RetrieverError, match="make index"):
        query_encoder_revision(Settings(_env_file=None), tmp_path)


def test_query_encoder_model_must_match_the_index(tmp_path: Path) -> None:
    write_manifest(tmp_path / "pcos", "test/old-query", "q7")
    settings = Settings(_env_file=None, query_encoder_model="test/query")
    with pytest.raises(RetrieverError, match="built for test/old-query"):
        query_encoder_revision(settings, tmp_path)


def test_build_retriever_needs_a_pinecone_key(tmp_path: Path) -> None:
    with pytest.raises(RetrieverError, match="PINECONE_API_KEY"):
        build_retriever(Settings(_env_file=None), processed_dir=tmp_path)


class OfflineHub:
    """A local model cache; any attempt to reach the Hub fails the test."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch) -> None:
        self.snapshots: set[tuple[str, str]] = set()

        def no_hub(*_: Any, **__: Any) -> Any:
            raise AssertionError("the Hub must not be contacted")

        monkeypatch.setattr("huggingface_hub.HfApi", no_hub)
        monkeypatch.setattr("huggingface_hub.try_to_load_from_cache", self.try_to_load_from_cache)
        monkeypatch.setattr("huggingface_hub.scan_cache_dir", self.scan_cache_dir)
        monkeypatch.setattr(retriever_module, "pinecone_client", lambda settings: FakePinecone())

    def try_to_load_from_cache(
        self, repo_id: str, filename: str, revision: str | None = None
    ) -> str | None:
        return f"/cache/{revision}/{filename}" if (repo_id, revision) in self.snapshots else None

    def scan_cache_dir(self) -> SimpleNamespace:
        repos = [
            SimpleNamespace(
                repo_id=repo_id,
                repo_type="model",
                revisions=[
                    SimpleNamespace(
                        commit_hash=revision,
                        refs=frozenset(),
                        files=[SimpleNamespace(file_name="config.json")],
                    )
                ],
            )
            for repo_id, revision in self.snapshots
        ]
        return SimpleNamespace(repos=repos)


SERVING_SETTINGS = {
    "query_encoder_model": "test/query",
    "reranker_model": "test/cross",
    "embedding_device": "cpu",
}


def test_build_retriever_takes_models_from_the_local_cache(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    hub = OfflineHub(monkeypatch)
    hub.snapshots |= {("test/query", "q7"), ("test/cross", "c3")}
    write_manifest(tmp_path / "pcos", "test/query", "q7")

    built = build_retriever(Settings(_env_file=None, **SERVING_SETTINGS), processed_dir=tmp_path)

    assert built._reranker is not None
    assert built._reranker.revision == "c3"


def test_build_retriever_fails_when_the_query_encoder_is_not_cached(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    hub = OfflineHub(monkeypatch)
    hub.snapshots |= {("test/query", "older"), ("test/cross", "c3")}
    write_manifest(tmp_path / "pcos", "test/query", "q7")

    with pytest.raises(ModelNotCachedError, match="test/query at revision q7"):
        build_retriever(Settings(_env_file=None, **SERVING_SETTINGS), processed_dir=tmp_path)


def test_build_retriever_fails_when_the_reranker_is_not_cached(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    hub = OfflineHub(monkeypatch)
    hub.snapshots |= {("test/query", "q7")}
    write_manifest(tmp_path / "pcos", "test/query", "q7")
    settings = Settings(_env_file=None, **SERVING_SETTINGS)

    with pytest.raises(ModelNotCachedError, match="hf download test/cross"):
        build_retriever(settings, processed_dir=tmp_path)
    assert build_retriever(settings, rerank=False, processed_dir=tmp_path)._reranker is None


def test_warm_up_runs_both_models(setup: Setup) -> None:
    retriever = setup.retriever()
    assert not retriever.models_loaded

    retriever.warm_up()

    assert retriever.models_loaded
    assert setup.encoder.calls == [["warm up"]]
    assert setup.reranker.calls == [("warm up", [("warm up", "warm up")])]


def test_warm_up_without_reranker(setup: Setup) -> None:
    retriever = setup.retriever(reranker=None)
    retriever.warm_up()
    assert retriever.models_loaded


def test_checks_count_papers_and_vectors(setup: Setup) -> None:
    retriever = setup.retriever()
    assert retriever.check_store("pcos") == len(PAPERS)
    assert retriever.check_index("pcos") == len(SCORES)


def test_model_names_are_recorded(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    hub = OfflineHub(monkeypatch)
    hub.snapshots |= {("test/query", "q7abcdef123"), ("test/cross", "c3abcdef456")}
    write_manifest(tmp_path / "pcos", "test/query", "q7abcdef123")
    settings = Settings(_env_file=None, **SERVING_SETTINGS)

    models = build_retriever(settings, processed_dir=tmp_path).models
    assert (models.query_encoder, models.reranker) == ("test/query@q7abcde", "test/cross@c3abcde")
    plain = build_retriever(settings, rerank=False, processed_dir=tmp_path).models
    assert plain.reranker is None
