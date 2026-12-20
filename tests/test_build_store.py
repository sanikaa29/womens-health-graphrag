import os
import sqlite3
from datetime import UTC, datetime
from pathlib import Path

import pytest

from backend.retrieval.chunk_store import ChunkStore
from ingestion import s04_build_store as s04
from ingestion.chunking import TokenCounter
from ingestion.pubmed_parser import Paper
from ingestion.pubtator_parser import Entity, Relation
from ingestion.s02_fetch_metadata import write_jsonl
from ingestion.s03_fetch_entities import PaperEntities
from tests.factories import make_paper


def count_words(title: str, text: str) -> int:
    return len(title.split()) + len(text.split()) + 3


def long_sentence(words: int) -> str:
    return " ".join(["Word"] + ["word"] * (words - 2) + ["word."])


def papers() -> list[Paper]:
    return [
        make_paper(
            "1",
            sections=[
                ("BACKGROUND", "PCOS is common. Metformin vs. placebo is debated."),
                ("RESULTS", "HOMA-IR fell (P < 0.05). The OR was 1.5 (95% CI 1.1-2.0)."),
            ],
        ),
        make_paper("2", abstract="An unstructured abstract. It has two sentences."),
        make_paper(
            "3",
            sections=[
                ("METHODS", " ".join([long_sentence(150)] * 3)),
                ("RESULTS", " ".join([long_sentence(150)] * 2)),
            ],
        ),
    ]


def annotations() -> list[PaperEntities]:
    entity = Entity(
        identifier="MESH:D008687",
        type="Chemical",
        name="metformin",
        concept_name="Metformin",
        mentions=["metformin"],
        count=2,
        in_title=True,
    )
    relation = Relation(
        type="Negative_Correlation", entity1="MESH:D008687", entity2="MESH:D011085", score=0.9
    )
    return [
        PaperEntities(pmid="1", found=True, entities=[entity], relations=[relation], skipped=0),
        PaperEntities(pmid="2", found=False, entities=[], relations=[], skipped=0),
        PaperEntities(pmid="99", found=True, entities=[entity], relations=[], skipped=0),
    ]


class CountingTokenizer:
    def __init__(self) -> None:
        self.loads = 0

    def __call__(self, model_name: str) -> TokenCounter:
        self.loads += 1
        return count_words


@pytest.fixture
def tokenizer(monkeypatch: pytest.MonkeyPatch) -> CountingTokenizer:
    loader = CountingTokenizer()
    monkeypatch.setattr(s04, "build_token_counter", loader)
    return loader


@pytest.fixture
def workspace(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setattr(s04, "RAW_DIR", tmp_path / "raw")
    monkeypatch.setattr(s04, "PROCESSED_DIR", tmp_path / "processed")
    write_jsonl(tmp_path / "raw" / "pcos" / s04.PAPERS_FILENAME, papers())
    write_jsonl(tmp_path / "processed" / "pcos" / s04.ENTITIES_FILENAME, annotations())
    return tmp_path


def store_path(workspace: Path) -> Path:
    return workspace / "processed" / "pcos" / s04.STORE_FILENAME


def age(path: Path, seconds: float) -> None:
    stamp = path.stat().st_mtime - seconds
    os.utime(path, (stamp, stamp))


def test_builds_store_and_prints_summary(
    workspace: Path, tokenizer: CountingTokenizer, capsys: pytest.CaptureFixture[str]
) -> None:
    assert s04.main(["--condition", "pcos"]) == 0

    out = capsys.readouterr().out
    assert "Papers: 3" in out
    assert "several chunks  1 (at most 2)" in out
    assert "median 28, p95 457, max 457 (limit 512)" in out
    assert "Entities: 1\nRelations: 1" in out
    assert "Skipped entities of 1 papers not in papers.jsonl" in out
    assert tokenizer.loads == 1

    with ChunkStore(store_path(workspace)) as store:
        assert [c.chunk_id for c in store.get_chunks_for_paper("3")] == [
            "3:methods:0",
            "3:results:1",
        ]
        assert [s.text for s in store.get_sentences("1")] == [
            "PCOS is common.",
            "Metformin vs. placebo is debated.",
            "HOMA-IR fell (P < 0.05).",
            "The OR was 1.5 (95% CI 1.1-2.0).",
        ]
        assert store.get_paper("1").authors == ["Ada Lovelace"]
        assert [e.identifier for e in store.get_entities("1")] == ["MESH:D008687"]
        assert store.get_entities("2") == []
        assert s04.StoreSummary.model_validate_json(store.build_info()["summary"]).chunks == 4


def test_every_record_maps_to_an_existing_paper(
    workspace: Path, tokenizer: CountingTokenizer
) -> None:
    s04.main(["--condition", "pcos"])

    connection = sqlite3.connect(store_path(workspace))
    assert connection.execute("PRAGMA foreign_key_check").fetchall() == []
    for table in ("chunks", "sentences", "entities", "relations"):
        orphans = connection.execute(
            f"SELECT COUNT(*) FROM {table} WHERE pmid NOT IN (SELECT pmid FROM papers)"
        ).fetchone()
        assert orphans == (0,)
    papers_without_chunks = connection.execute(
        "SELECT COUNT(*) FROM papers WHERE pmid NOT IN (SELECT pmid FROM chunks)"
    ).fetchone()
    assert papers_without_chunks == (0,)
    assert connection.execute("SELECT MAX(token_count) FROM chunks").fetchone()[0] <= 512
    for abstract, start, end, text in connection.execute(
        "SELECT abstract, start_char, end_char, text FROM sentences JOIN papers USING (pmid)"
    ):
        assert abstract[start:end] == text
    connection.close()


def test_rerun_uses_existing_store_without_loading_the_tokenizer(
    workspace: Path, tokenizer: CountingTokenizer, capsys: pytest.CaptureFixture[str]
) -> None:
    s04.main(["--condition", "pcos"])
    built = store_path(workspace).stat().st_mtime_ns
    capsys.readouterr()

    assert s04.main(["--condition", "pcos"]) == 0

    out = capsys.readouterr().out
    assert out.startswith("Using existing")
    assert "Papers: 3" in out
    assert tokenizer.loads == 1
    assert store_path(workspace).stat().st_mtime_ns == built


@pytest.mark.parametrize(
    ("directory", "filename"),
    [("raw", s04.PAPERS_FILENAME), ("processed", s04.ENTITIES_FILENAME)],
)
def test_newer_input_triggers_rebuild(
    workspace: Path,
    tokenizer: CountingTokenizer,
    capsys: pytest.CaptureFixture[str],
    directory: str,
    filename: str,
) -> None:
    s04.main(["--condition", "pcos"])
    age(store_path(workspace), 60)
    capsys.readouterr()

    s04.main(["--condition", "pcos"])

    assert capsys.readouterr().out.startswith("Inputs have changed: rebuilding")
    assert tokenizer.loads == 2


def test_new_papers_appear_after_rebuild(workspace: Path, tokenizer: CountingTokenizer) -> None:
    s04.main(["--condition", "pcos"])
    age(store_path(workspace), 60)
    write_jsonl(
        workspace / "raw" / "pcos" / s04.PAPERS_FILENAME,
        [*papers(), make_paper("4", abstract="New paper.")],
    )

    s04.main(["--condition", "pcos"])

    with ChunkStore(store_path(workspace)) as store:
        assert [c.chunk_id for c in store.get_chunks_for_paper("4")] == ["4:abstract:0"]


def built_at(workspace: Path) -> datetime:
    with ChunkStore(store_path(workspace)) as store:
        return datetime.fromisoformat(store.build_info()[s04.BUILT_AT_KEY])


def test_records_build_time(workspace: Path, tokenizer: CountingTokenizer) -> None:
    before = datetime.now(UTC)
    s04.main(["--condition", "pcos"])
    assert before <= built_at(workspace) <= datetime.now(UTC)


def test_force_rebuilds(workspace: Path, tokenizer: CountingTokenizer) -> None:
    s04.main(["--condition", "pcos"])
    first = built_at(workspace)
    s04.main(["--condition", "pcos", "--force"])
    assert tokenizer.loads == 2
    assert built_at(workspace) > first


def test_unreadable_store_is_rebuilt(
    workspace: Path, tokenizer: CountingTokenizer, capsys: pytest.CaptureFixture[str]
) -> None:
    path = store_path(workspace)
    path.write_bytes(b"not a database")

    s04.main(["--condition", "pcos"])

    assert "has no readable summary: rebuilding" in capsys.readouterr().out
    with ChunkStore(path) as store:
        assert store.get_paper("1") is not None


def test_failed_rebuild_keeps_the_previous_store(
    workspace: Path, tokenizer: CountingTokenizer, monkeypatch: pytest.MonkeyPatch
) -> None:
    s04.main(["--condition", "pcos"])
    before = store_path(workspace).read_bytes()

    def fail(title: str, text: str) -> int:
        raise RuntimeError("tokenizer broke")

    monkeypatch.setattr(s04, "build_token_counter", lambda model_name: fail)
    with pytest.raises(RuntimeError, match="tokenizer broke"):
        s04.main(["--condition", "pcos", "--force"])

    assert store_path(workspace).read_bytes() == before
    assert sorted(p.name for p in store_path(workspace).parent.iterdir()) == sorted(
        [s04.ENTITIES_FILENAME, s04.STORE_FILENAME]
    )


@pytest.mark.parametrize(
    ("missing", "step"),
    [
        (Path("raw") / "pcos" / s04.PAPERS_FILENAME, "s02_fetch_metadata"),
        (Path("processed") / "pcos" / s04.ENTITIES_FILENAME, "s03_fetch_entities"),
    ],
)
def test_missing_inputs(workspace: Path, missing: Path, step: str) -> None:
    (workspace / missing).unlink()
    with pytest.raises(SystemExit, match=f"ingestion.{step} --condition pcos"):
        s04.main(["--condition", "pcos"])


def test_tokenizer_not_cached(monkeypatch: pytest.MonkeyPatch) -> None:
    def not_cached(model_name: str) -> TokenCounter:
        raise OSError("not found in the cache")

    monkeypatch.setattr(s04, "load_token_counter", not_cached)
    with pytest.raises(SystemExit, match="not cached; download them once"):
        s04.build_token_counter("ncbi/MedCPT-Article-Encoder")


def test_summary() -> None:
    contents = s04.prepare_contents(papers(), annotations(), count_words, progress=False)
    summary = s04.summarize(contents, "test-tokenizer")

    assert summary.model_dump() == {
        "papers": 3,
        "chunks": 4,
        "split_papers": 1,
        "max_chunks_per_paper": 2,
        "tokens_median": 28,
        "tokens_p95": 457,
        "tokens_max": 457,
        "sentences": 11,
        "sentences_per_paper_median": 4,
        "sentences_per_paper_max": 5,
        "entities": 1,
        "relations": 1,
        "unknown_entity_papers": 1,
        "tokenizer": "test-tokenizer",
    }
