import hashlib
import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from backend.config import Settings
from backend.retrieval.chunk_store import build_store
from backend.retrieval.embedding_manifest import IDS_FILENAME, load_embeddings
from backend.retrieval.encoders import EMBEDDING_DIMENSION
from backend.retrieval.vector_index import VectorIndex, VectorIndexError
from ingestion import s05_embed_index as s05
from ingestion.pubmed_parser import Paper
from ingestion.s04_build_store import BUILT_AT_KEY, STORE_FILENAME, prepare_contents
from tests.factories import make_paper
from tests.fake_pinecone import FakePinecone


def fake_vector(text: str) -> np.ndarray:
    seed = int(hashlib.sha256(text.encode()).hexdigest()[:8], 16)
    return np.random.default_rng(seed).normal(size=EMBEDDING_DIMENSION).astype(np.float32)


class FakeEncoder:
    def __init__(self, device: str, salt: str = "") -> None:
        self.device = device
        self.batch_size = 16
        self.salt = salt
        self.articles: list[int] = []
        self.queries: list[int] = []

    def encode_articles(
        self, pairs: Sequence[tuple[str, str]], *, progress: bool = False
    ) -> np.ndarray:
        self.articles.append(len(pairs))
        return np.stack([fake_vector(title + text + self.salt) for title, text in pairs])

    def encode_queries(self, queries: Sequence[str]) -> np.ndarray:
        self.queries.append(len(queries))
        return np.stack([fake_vector(query) for query in queries])


def count_words(title: str, text: str) -> int:
    return len(title.split()) + len(text.split()) + 3


def papers() -> list[Paper]:
    long_section = " ".join(["Word " + "word " * 148 + "word."] * 4)
    undated = make_paper("3", abstract="No year or tier.")
    undated.year = None
    undated.tier = None
    return [
        make_paper("1", sections=[("BACKGROUND", "Metformin helps."), ("RESULTS", "P < 0.05.")]),
        make_paper("2", sections=[("METHODS", long_section), ("RESULTS", long_section)]),
        undated,
    ]


ALL_CHUNKS = [
    "1:abstract:0",
    "2:methods:0",
    "2:methods:1",
    "2:results:2",
    "2:results:3",
    "3:abstract:0",
]


def write_store(directory: Path, built_at: str, paper_list: list[Paper] | None = None) -> None:
    contents = prepare_contents(paper_list or papers(), [], count_words, progress=False)
    build_store(
        directory / STORE_FILENAME,
        papers=contents.papers,
        sentences=contents.sentences,
        chunks=contents.chunks,
        entities=[],
        relations=[],
        info={BUILT_AT_KEY: built_at},
    )


class Harness:
    def __init__(self, directory: Path) -> None:
        self.directory = directory
        self.revisions = s05.Revisions(article="a1", query="q1")
        self.encoder = FakeEncoder("mps")
        self.cpu_encoder = FakeEncoder("cpu")
        self.client = FakePinecone()
        self.client.data.page_size = 3

    def build_encoder(
        self, settings: Settings, revisions: s05.Revisions, device: str | None = None
    ) -> FakeEncoder:
        assert revisions == self.revisions
        return self.cpu_encoder if device == "cpu" else self.encoder

    def build_index(self, settings: Settings, namespace: str) -> VectorIndex:
        return VectorIndex(self.client, settings.pinecone_index, namespace, sleep=lambda _: None)

    @property
    def stored(self) -> dict[str, dict[str, Any]]:
        return self.client.data.namespaces.get("pcos", {})


@pytest.fixture
def harness(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Harness:
    directory = tmp_path / "pcos"
    write_store(directory, "2026-01-01T00:00:00+00:00")
    state = Harness(directory)
    monkeypatch.setattr(s05, "PROCESSED_DIR", tmp_path)
    monkeypatch.setattr(s05, "get_settings", lambda: Settings(_env_file=None))
    monkeypatch.setattr(s05, "resolve_revisions", lambda settings: state.revisions)
    monkeypatch.setattr(s05, "build_encoder", state.build_encoder)
    monkeypatch.setattr(s05, "build_index", state.build_index)
    return state


def run(*extra: str) -> int:
    return s05.main(["--condition", "pcos", *extra])


def test_first_run_embeds_saves_and_indexes(
    harness: Harness, capsys: pytest.CaptureFixture[str]
) -> None:
    assert run() == 0

    assert harness.encoder.articles == [6]
    assert harness.client.created[0]["metric"] == "dotproduct"
    assert sorted(harness.stored) == ALL_CHUNKS

    saved = load_embeddings(harness.directory)
    assert saved is not None
    assert saved.embeddings.shape == (6, EMBEDDING_DIMENSION)
    assert saved.embeddings.dtype == np.float32
    assert saved.ids == ALL_CHUNKS
    manifest = saved.manifest
    assert (manifest.article_revision, manifest.query_revision) == ("a1", "q1")
    assert manifest.article_model == "ncbi/MedCPT-Article-Encoder"
    assert manifest.store_built_at == "2026-01-01T00:00:00+00:00"
    assert (manifest.device, manifest.batch_size, manifest.chunk_count) == ("mps", 16, 6)
    for chunk_id, embedding in zip(saved.ids, saved.embeddings, strict=True):
        assert harness.stored[chunk_id]["values"] == pytest.approx(embedding.tolist())

    out = capsys.readouterr().out
    assert "Created Pinecone index womens-health" in out
    assert "Chunks embedded: 6 (6 embedded now)" in out
    assert "Vectors upserted: 6" in out
    assert "Vectors in the namespace: 6" in out
    assert "Consistency (6 chunks re-embedded on cpu): min cosine 1.000000" in out
    assert out.count("Q: ") == 3
    assert harness.encoder.queries == [3]


def test_metadata_has_paper_fields_and_no_text(harness: Harness) -> None:
    run()

    first = harness.stored["1:abstract:0"]["metadata"]
    assert first == {
        "pmid": "1",
        "condition": "pcos",
        "year": 2024,
        "study_type": "RCT",
        "evidence_weight": 0.8,
        "tier": 2,
        "section": "abstract",
    }
    assert harness.stored["3:abstract:0"]["metadata"] == {
        "pmid": "3",
        "condition": "pcos",
        "study_type": "RCT",
        "evidence_weight": 0.8,
        "section": "abstract",
    }


def test_rerun_does_no_embedding_upserting_or_checks(
    harness: Harness, capsys: pytest.CaptureFixture[str]
) -> None:
    run()
    upserts = list(harness.client.data.upserts)
    capsys.readouterr()

    assert run() == 0

    assert harness.encoder.articles == [6]
    assert harness.encoder.queries == [3]
    assert harness.cpu_encoder.articles == [6]
    assert harness.client.data.upserts == upserts
    out = capsys.readouterr().out
    assert "Chunks embedded: 0 (6 reused from the saved embeddings)" in out
    assert "Vectors upserted: 0" in out
    assert "Consistency" not in out


def test_check_flag_runs_checks_without_embedding(
    harness: Harness, capsys: pytest.CaptureFixture[str]
) -> None:
    run()
    capsys.readouterr()

    run("--check")

    assert harness.encoder.articles == [6]
    assert harness.cpu_encoder.articles == [6, 6]
    out = capsys.readouterr().out
    assert "Consistency" in out
    assert out.count("Q: ") == 3


@pytest.mark.parametrize(
    "revisions",
    [s05.Revisions(article="a2", query="q1"), s05.Revisions(article="a1", query="q2")],
    ids=["article", "query"],
)
def test_new_model_revision_re_embeds(
    harness: Harness, capsys: pytest.CaptureFixture[str], revisions: s05.Revisions
) -> None:
    run()
    upserts = len(harness.client.data.upserts)
    harness.revisions = revisions
    capsys.readouterr()

    run()

    assert harness.encoder.articles == [6, 6]
    assert len(harness.client.data.upserts) > upserts
    assert "embedding again" in capsys.readouterr().out
    manifest = load_embeddings(harness.directory).manifest
    assert (manifest.article_revision, manifest.query_revision) == (
        revisions.article,
        revisions.query,
    )


def test_rebuilt_store_re_embeds_and_removes_stale_vectors(
    harness: Harness, capsys: pytest.CaptureFixture[str]
) -> None:
    run()
    write_store(harness.directory, "2026-02-01T00:00:00+00:00", papers()[:1])
    capsys.readouterr()

    run()

    assert harness.encoder.articles == [6, 1]
    assert sorted(harness.stored) == ["1:abstract:0"]
    assert "Deleted 5 vectors" in capsys.readouterr().out


def test_namespace_missing_vectors_is_refilled_without_re_embedding(harness: Harness) -> None:
    run()
    harness.client.data.delete(ids=["2:methods:0"], namespace="pcos")

    run()

    assert harness.encoder.articles == [6]
    assert "2:methods:0" in harness.stored


def test_force_re_embeds_and_upserts(harness: Harness) -> None:
    run()
    upserts = len(harness.client.data.upserts)

    run("--force")

    assert harness.encoder.articles == [6, 6]
    assert len(harness.client.data.upserts) == upserts + 1


def test_failed_consistency_check_stops(harness: Harness) -> None:
    harness.cpu_encoder.salt = "different"
    with pytest.raises(SystemExit, match="differ from cpu embeddings"):
        run()


def test_index_with_wrong_shape_stops(harness: Harness) -> None:
    harness.client.indexes["womens-health"] = (384, "cosine")
    with pytest.raises(VectorIndexError, match="dimension 384"):
        run()
    assert harness.stored == {}


def test_missing_store(harness: Harness) -> None:
    (harness.directory / STORE_FILENAME).unlink()
    with pytest.raises(SystemExit, match="s04_build_store --condition pcos first"):
        run()


def test_store_without_build_time(harness: Harness) -> None:
    contents = prepare_contents(papers(), [], count_words, progress=False)
    build_store(
        harness.directory / STORE_FILENAME,
        papers=contents.papers,
        sentences=contents.sentences,
        chunks=contents.chunks,
        entities=[],
        relations=[],
        info={},
    )
    with pytest.raises(SystemExit, match="has no build time"):
        run()


def test_unreadable_saved_embeddings_are_ignored(harness: Harness) -> None:
    run()
    ids_path = harness.directory / IDS_FILENAME
    ids_path.write_text(json.dumps(["only-one"]), encoding="utf-8")
    assert load_embeddings(harness.directory) is None

    run()

    assert harness.encoder.articles == [6, 6]


def test_wait_for_count_polls_until_pinecone_catches_up(harness: Harness) -> None:
    index = harness.build_index(Settings(_env_file=None), "pcos")
    harness.client.indexes["womens-health"] = (EMBEDDING_DIMENSION, "dotproduct")
    harness.client.data.namespaces["pcos"] = {"a": {}, "b": {}, "c": {}}
    harness.client.data.stale_counts = [0, 1]
    sleeps: list[float] = []

    count = s05.wait_for_count(index, 3, timeout=60, poll=2, clock=lambda: 0.0, sleep=sleeps.append)

    assert count == 3
    assert sleeps == [2, 2]


def test_wait_for_count_gives_up_after_timeout(harness: Harness) -> None:
    index = harness.build_index(Settings(_env_file=None), "pcos")
    harness.client.indexes["womens-health"] = (EMBEDDING_DIMENSION, "dotproduct")
    times = iter([0.0, 5.0, 11.0])

    count = s05.wait_for_count(
        index, 3, timeout=10, poll=1, clock=lambda: next(times), sleep=lambda _: None
    )

    assert count == 0


def test_build_index_needs_a_pinecone_key() -> None:
    with pytest.raises(SystemExit, match="PINECONE_API_KEY is not set"):
        s05.build_index(Settings(_env_file=None), "pcos")
