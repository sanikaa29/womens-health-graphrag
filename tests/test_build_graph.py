from pathlib import Path
from typing import Any

import pytest

import ingestion.s07_build_graph as s07
from backend.config import Settings
from backend.graph.loader import GraphRows, LoadCounts
from backend.graph.summary import ConceptCount, Count, GraphSummary, SharedFinding
from backend.retrieval.chunk_store import STORE_FILENAME, build_store
from ingestion.s04_build_store import BUILT_AT_KEY
from ingestion.s07_build_graph import BuildResult, build_graph, extraction_model, format_summary
from tests.factories import make_entity, make_sentences, make_stored_paper
from tests.test_graph_loader import make_claim, run_line

EMPTY_ROWS = GraphRows(papers=[], study_types=[], concepts=[], mentions=[], claims=[])


class FakeWriter:
    def __init__(self, stored: str | None) -> None:
        self.stored = stored
        self.calls: list[str] = []

    def stored_fingerprint(self, condition: str) -> str | None:
        self.calls.append(f"read {condition}")
        return self.stored

    def clear_condition(self, condition: str) -> None:
        self.calls.append(f"clear {condition}")

    def load(self, rows: GraphRows) -> LoadCounts:
        self.calls.append("load")
        return LoadCounts(papers=0, study_types=0, concepts=0, mentions=0, claims=0)

    def remove_orphans(self) -> None:
        self.calls.append("remove orphans")

    def record_build(self, condition: str, value: str) -> None:
        self.calls.append(f"record {condition} {value}")


def test_rebuilds_in_order_when_inputs_changed() -> None:
    writer = FakeWriter(stored="old")

    counts = build_graph(writer, "pcos", EMPTY_ROWS, "new", force=False)  # type: ignore[arg-type]

    assert counts is not None
    assert writer.calls == ["read pcos", "clear pcos", "load", "remove orphans", "record pcos new"]


def test_skips_when_nothing_changed() -> None:
    writer = FakeWriter(stored="same")

    counts = build_graph(writer, "pcos", EMPTY_ROWS, "same", force=False)  # type: ignore[arg-type]

    assert counts is None
    assert writer.calls == ["read pcos"]


def test_force_rebuilds_without_reading_the_fingerprint() -> None:
    writer = FakeWriter(stored="same")

    counts = build_graph(writer, "pcos", EMPTY_ROWS, "same", force=True)  # type: ignore[arg-type]

    assert counts is not None
    assert writer.calls[0] == "clear pcos"


def test_first_build_has_no_fingerprint() -> None:
    writer = FakeWriter(stored=None)

    assert build_graph(writer, "pcos", EMPTY_ROWS, "v", force=False) is not None  # type: ignore[arg-type]


@pytest.mark.parametrize(
    ("provider", "expected"), [("gemini", "gemini-test"), ("ollama", "local-test")]
)
def test_extraction_model(provider: str, expected: str) -> None:
    settings = Settings(
        _env_file=None,
        extraction_llm_provider=provider,
        gemini_model="gemini-test",
        ollama_model="local-test",
    )

    assert extraction_model(settings) == expected


SUMMARY = GraphSummary(
    nodes=[Count(name="Paper", count=3000), Count(name="Claim", count=12)],
    relationships=[Count(name="MENTIONS", count=20000)],
    papers=3000,
    papers_with_claims=2,
    entity_concepts=3,
    text_concepts=1,
    top_subjects=[ConceptCount(name="Metformin", key="ent:Chemical:MESH:D008687", papers=2)],
    top_outcomes=[ConceptCount(name="HOMA-IR", key="txt:homa-ir", papers=2)],
    shared_findings=1,
    largest_findings=[
        SharedFinding(
            key="tx:a>b",
            subject="Metformin",
            outcome="HOMA-IR",
            claim_type="treatment_effect",
            papers=2,
            positive=2,
            neutral=1,
            negative=0,
            study_types=[("Meta-Analysis", 1), ("Other", 1)],
        )
    ],
)


def test_format_summary_after_a_rebuild() -> None:
    result = BuildResult(
        skipped=False,
        counts=LoadCounts(papers=3000, study_types=9, concepts=4, mentions=20000, claims=12),
        claims_skipped={"other model": 5, "other prompt version": 3},
        seconds=4.2,
    )

    text = format_summary(result, SUMMARY)

    assert "Graph rebuilt in 4.2 s" in text
    assert "Claims loaded: 12" in text
    assert "Papers: 3,000 loaded, 2 with claims" in text
    assert "Claims skipped: other model 5, other prompt version 3" in text
    assert "3 from entities (75%), 1 from text (25%)" in text
    assert "Metformin  [ent:Chemical:MESH:D008687]" in text
    assert "Findings supported by 2 or more papers: 1" in text
    assert "claims +1: 2, 0: 1, -1: 0  [Meta-Analysis 1, Other 1]" in text


def test_format_summary_when_skipped() -> None:
    result = BuildResult(skipped=True, counts=None, claims_skipped={}, seconds=0.1)

    text = format_summary(result, SUMMARY)

    assert "load skipped (pass --force to rebuild)" in text
    assert "Claims loaded" not in text
    assert "Claims skipped: none" in text


def build_fixture_store(directory: Path) -> None:
    pmids = ["1", "2"]
    build_store(
        directory / STORE_FILENAME,
        papers=[make_stored_paper(pmid) for pmid in pmids],
        sentences=[s for p in pmids for s in make_sentences(p, [("RESULTS", "Metformin helped.")])],
        chunks=[],
        entities=[make_entity("MESH:D008687", ["metformin"], pmid=pmid) for pmid in pmids],
        relations=[],
        info={BUILT_AT_KEY: "2026-12-20T00:00:00Z"},
    )
    (directory / "claims.jsonl").write_text(make_claim("1").model_dump_json() + "\n")
    (directory / "claim_runs.jsonl").write_text(run_line("1") + "\n")


def test_main_builds_from_the_store_and_finished_claims(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    build_fixture_store(tmp_path / "pcos")
    built: list[Any] = []

    class Driver:
        def __enter__(self) -> "Driver":
            return self

        def __exit__(self, *_: object) -> None:
            pass

    def fake_build(writer: Any, condition: str, rows: GraphRows, value: str, *, force: bool):
        built.append((condition, rows, force))
        return LoadCounts(papers=2, study_types=1, concepts=2, mentions=2, claims=1)

    settings = Settings(_env_file=None, gemini_model="gemini-test", extraction_prompt_version="v2")
    monkeypatch.setattr(s07, "PROCESSED_DIR", tmp_path)
    monkeypatch.setattr(s07, "get_settings", lambda: settings)
    monkeypatch.setattr(s07, "connect", lambda _: Driver())
    monkeypatch.setattr(s07, "ensure_schema", lambda _: None)
    monkeypatch.setattr(s07, "build_graph", fake_build)
    monkeypatch.setattr(s07, "summarize_graph", lambda *_: SUMMARY)

    assert s07.main(["--condition", "pcos", "--force"]) == 0

    [(condition, rows, force)] = built
    assert (condition, force) == ("pcos", True)
    assert [p["pmid"] for p in rows.papers] == ["1", "2"]
    assert [c["claim_id"] for c in rows.claims] == ["1:c0"]
    assert len(rows.mentions) == 2
    assert "Model gemini-test, prompt extract_claims_v2" in capsys.readouterr().out


def test_main_without_a_store(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(s07, "PROCESSED_DIR", tmp_path)

    with pytest.raises(SystemExit, match="s04_build_store"):
        s07.main(["--condition", "pcos"])
