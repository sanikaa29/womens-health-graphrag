import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest

from backend.claims.models import Claim, EntityLink, ExtractionMeta
from backend.config import load_normalization_config
from backend.graph.findings import FindingRows
from backend.graph.loader import (
    BATCH_SIZE,
    DELETE_CLAIMS,
    DELETE_FINDINGS,
    DELETE_ORPHANS,
    DELETE_PAPERS,
    MERGE_ABOUT,
    MERGE_CLAIM_COMPARATORS,
    MERGE_CLAIMS,
    MERGE_CONCEPTS,
    MERGE_CONTRADICTS,
    MERGE_FINDING_COMPARATORS,
    MERGE_FINDINGS,
    MERGE_MENTIONS,
    MERGE_PAPERS,
    MERGE_STANCES,
    MERGE_STUDY_TYPES,
    MERGE_SUPPORTS,
    GraphWriter,
    SentencePlace,
    apply_concept_map,
    batches,
    build_rows,
    claim_concepts,
    entity_names,
    fingerprint,
    group_entities,
    read_finished_claims,
    with_findings,
)
from backend.graph.normalize import ConceptMap, ConceptRef, Merge
from tests.factories import make_entity, make_stored_paper
from tests.fake_llm import claim_item

MODEL, PROMPT = "gemini-test", "extract_claims_v2"
WEIGHTS = {"Randomized Controlled Trial": 0.8, "default": 0.3}
RULES = load_normalization_config()
NOW = datetime(2026, 12, 20, tzinfo=UTC)


def make_claim(
    pmid: str,
    n: int = 0,
    *,
    model: str = MODEL,
    prompt_version: str = PROMPT,
    subject_entity: EntityLink | None = None,
    outcome_entity: EntityLink | None = None,
    **overrides: Any,
) -> Claim:
    item = claim_item(pmid, 1, "Metformin reduced insulin resistance", **overrides)
    return Claim(
        **item,
        claim_id=f"{pmid}:c{n}",
        pmid=pmid,
        subject_entity=subject_entity,
        outcome_entity=outcome_entity,
        meta=ExtractionMeta(model=model, prompt_version=prompt_version, extracted_at=NOW),
    )


def run_line(pmid: str, status: str = "ok", model: str = MODEL, prompt: str = PROMPT) -> str:
    return json.dumps(
        {
            "pmid": pmid,
            "model": model,
            "prompt_version": prompt,
            "status": status,
            "seconds": 1.0,
            "finished_at": NOW.isoformat(),
        }
    )


def write_files(
    tmp_path: Path, claims: list[Claim], runs: list[str], tail: str = ""
) -> tuple[Path, Path]:
    claims_path, runs_path = tmp_path / "claims.jsonl", tmp_path / "claim_runs.jsonl"
    claims_path.write_text("".join(c.model_dump_json() + "\n" for c in claims) + tail)
    runs_path.write_text("".join(line + "\n" for line in runs))
    return claims_path, runs_path


def test_reads_only_finished_claims_of_the_current_model_and_prompt(tmp_path: Path) -> None:
    claims = [
        make_claim("1"),
        make_claim("1", 1, prompt_version="extract_claims_v1"),
        make_claim("2", model="qwen3:8b"),
        make_claim("3"),
        make_claim("4"),
    ]
    runs = [run_line("1"), run_line("2", model="qwen3:8b"), run_line("3", status="failed")]

    result = read_finished_claims(*write_files(tmp_path, claims, runs), MODEL, PROMPT)

    assert [c.claim_id for c in result.claims] == ["1:c0"]
    assert result.skipped == {
        "other prompt version": 1,
        "other model": 1,
        "unfinished paper": 2,
    }


def test_a_line_still_being_written_is_ignored(tmp_path: Path) -> None:
    partial = make_claim("2").model_dump_json()[:40]
    paths = write_files(tmp_path, [make_claim("1")], [run_line("1")], tail=partial)

    result = read_finished_claims(*paths, MODEL, PROMPT)

    assert [c.claim_id for c in result.claims] == ["1:c0"]


def test_missing_files_mean_no_claims(tmp_path: Path) -> None:
    result = read_finished_claims(tmp_path / "a.jsonl", tmp_path / "b.jsonl", MODEL, PROMPT)

    assert (result.claims, result.skipped) == ([], {})


METFORMIN = make_entity("MESH:D008687", ["metformin"], pmid="1", concept_name="Metformin")
CHROMOSOME_10 = make_entity("10", ["chromosome 10"], pmid="1", type="Chromosome")


def test_build_rows() -> None:
    papers = [
        make_stored_paper("1", study_type="Randomized Controlled Trial"),
        make_stored_paper("2", study_type="Other"),
    ]
    women = make_entity("9606", ["women"], pmid="1", type="Species")
    entities = group_entities(
        [METFORMIN, women, CHROMOSOME_10, make_entity("MESH:D008687", ["metformin"], pmid="2")]
    )
    claims = [
        make_claim(
            "1",
            subject="metformin",
            outcome="HOMA-IR",
            direction="improves",
            subject_entity=EntityLink(identifier="MESH:D008687", concept_name="Metformin"),
        ),
        make_claim(
            "1",
            1,
            claim_type="association",
            subject="HOMA-IR",
            outcome="Metformin",
            direction="decreased_risk",
            outcome_entity=EntityLink(identifier="MESH:D008687", concept_name="Metformin"),
        ),
    ]

    rows = build_rows(papers, entities, claims, WEIGHTS, RULES)

    assert [p["pmid"] for p in rows.papers] == ["1", "2"]
    assert rows.study_types == [
        {"name": "Other", "weight": 0.3},
        {"name": "Randomized Controlled Trial", "weight": 0.8},
    ]
    assert sorted((m["pmid"], m["key"]) for m in rows.mentions) == [
        ("1", "ent:Chemical:MESH:D008687"),
        ("2", "ent:Chemical:MESH:D008687"),
    ]
    assert {c["key"] for c in rows.concepts} == {"ent:Chemical:MESH:D008687", "txt:homa-ir"}
    first, second = rows.claims
    assert (first["subject_key"], first["outcome_key"]) == (
        "ent:Chemical:MESH:D008687",
        "txt:homa-ir",
    )
    assert first["finding_key"] == "tx:ent:Chemical:MESH:D008687>txt:homa-ir"
    assert first["polarity"] == 1
    assert (first["subject_text"], first["model"], first["prompt_version"]) == (
        "metformin",
        MODEL,
        PROMPT,
    )
    assert second["finding_key"] == "as:ent:Chemical:MESH:D008687|txt:homa-ir"
    assert second["polarity"] == -1


def test_build_rows_keys_active_comparators_into_the_finding() -> None:
    papers = [make_stored_paper("1")]
    entities = group_entities([METFORMIN])
    claims = [
        make_claim("1", 0, subject="metformin", outcome="hirsutism", comparator="OCPs"),
        make_claim("1", 1, subject="metformin", outcome="hirsutism", comparator="placebo"),
        make_claim(
            "1",
            2,
            claim_type="association",
            subject="metformin",
            outcome="hirsutism",
            direction="no_association",
            comparator="healthy women",
        ),
    ]
    places = {"1:s1": SentencePlace("RESULTS", 3)}

    rows = build_rows(papers, entities, claims, WEIGHTS, RULES, places)

    versus, plain, association = rows.claims
    metformin = "ent:Chemical:MESH:D008687"
    assert versus["comparator_key"] == "txt:ocps"
    assert versus["finding_key"] == f"tx:{metformin}>txt:hirsutism|vs:txt:ocps"
    assert plain["comparator_key"] is None
    assert plain["finding_key"] == f"tx:{metformin}>txt:hirsutism"
    assert association["comparator_key"] is None
    assert (versus["section"], versus["position"]) == ("RESULTS", 3)


def test_generic_arm_labels_are_keyed_by_paper() -> None:
    claims = [
        make_claim("1", 0, subject="Combined", outcome="BMI"),
        make_claim("2", 0, subject="Combined", outcome="BMI"),
    ]
    papers = [make_stored_paper("1"), make_stored_paper("2")]

    rows = build_rows(papers, {}, claims, WEIGHTS, RULES)

    assert [c["subject_key"] for c in rows.claims] == ["txt:1:combined", "txt:2:combined"]
    assert {c["key"]: c["type"] for c in rows.concepts}["txt:1:combined"] == "Label"


def test_claim_concepts_and_entity_names() -> None:
    papers = [make_stored_paper("1")]
    claims = [make_claim("1", 0, comparator="OCPs"), make_claim("1", 1)]
    rows = build_rows(papers, group_entities([METFORMIN]), claims, WEIGHTS, RULES)

    concepts, usage = claim_concepts(rows)

    assert {c.key for c in concepts} == {
        "ent:Chemical:MESH:D008687",
        "txt:insulin resistance",
        "txt:ocps",
    }
    assert usage["ent:Chemical:MESH:D008687"] == 2
    assert usage["txt:ocps"] == 1
    other = make_entity("MESH:D008687", ["Metformin hydrochloride"], pmid="2")
    assert entity_names([METFORMIN, other])["ent:Chemical:MESH:D008687"] == {
        "metformin",
        "Metformin",
        "Metformin hydrochloride",
    }


def test_apply_concept_map_sets_canonical_keys_and_aliases() -> None:
    rows = build_rows(
        [make_stored_paper("1")],
        group_entities([METFORMIN]),
        [make_claim("1", subject="metformin", outcome="HOMA-IR score")],
        WEIGHTS,
        RULES,
    )
    concept_map = ConceptMap(
        canonical={"txt:homa-ir score": "txt:homa-ir", "txt:homa-ir": "txt:homa-ir"},
        merges=[
            Merge(
                canonical="txt:homa-ir", members=["txt:homa-ir", "txt:homa-ir score"], source="auto"
            )
        ],
        added=[ConceptRef("txt:homa-ir", "HOMA-IR", "Text", None)],
    )

    applied = apply_concept_map(rows, concept_map, "pcos")

    concepts = {c["key"]: c for c in applied.concepts}
    assert concepts["txt:homa-ir score"]["canonical_key"] == "txt:homa-ir"
    assert concepts["txt:homa-ir score"]["merge_source"] == "auto"
    assert concepts["txt:homa-ir"]["aliases"] == ["HOMA-IR score"]
    assert concepts["txt:homa-ir"]["alias_keys"] == ["txt:homa-ir score"]
    assert concepts["ent:Chemical:MESH:D008687"]["canonical_key"] == "ent:Chemical:MESH:D008687"
    [claim] = applied.claims
    key = "tx:ent:Chemical:MESH:D008687>txt:homa-ir"
    assert claim["finding_key"] == "tx:ent:Chemical:MESH:D008687>txt:homa-ir score"
    assert (claim["canonical_finding_key"], claim["finding_id"]) == (key, f"pcos:{key}")
    assert claim["canonical_outcome_key"] == "txt:homa-ir"


def test_fingerprint_changes_with_any_input() -> None:
    base = dict(
        store_built_at="t1",
        weights=WEIGHTS,
        model=MODEL,
        prompt_version=PROMPT,
        claims=[make_claim("1")],
    )
    value = fingerprint(**base)

    assert value == fingerprint(**base)
    assert value == fingerprint(**{**base, "claims": list(reversed([make_claim("1")]))})
    for change in (
        {"store_built_at": "t2"},
        {"weights": {**WEIGHTS, "default": 0.2}},
        {"prompt_version": "extract_claims_v3"},
        {"claims": [make_claim("1"), make_claim("2")]},
        {"claims": [make_claim("1", direction="worsens")]},
        {"rules": {"grading": {"agreement_threshold": 0.8}}},
    ):
        assert fingerprint(**{**base, **change}) != value


def test_batches_of_500() -> None:
    rows = [{"n": n} for n in range(1201)]

    sizes = [len(batch) for batch in batches(rows)]

    assert BATCH_SIZE == 500
    assert sizes == [500, 500, 201]
    assert [row for batch in batches(rows) for row in batch] == rows


class FakeResult:
    def __init__(self, records: list[dict[str, Any]] | None = None) -> None:
        self.records = records or []

    def consume(self) -> None:
        pass


class FakeSession:
    def __init__(self, driver: "FakeDriver") -> None:
        self.driver = driver

    def __enter__(self) -> "FakeSession":
        return self

    def __exit__(self, *_: object) -> None:
        pass

    def run(self, query: str, **params: Any) -> FakeResult:
        self.driver.session_runs.append((query, params))
        return FakeResult()


class FakeDriver:
    def __init__(self, records: list[dict[str, Any]] | None = None) -> None:
        self.queries: list[tuple[str, dict[str, Any]]] = []
        self.session_runs: list[tuple[str, dict[str, Any]]] = []
        self.records = records

    def execute_query(self, query: str, **params: Any) -> FakeResult:
        self.queries.append((query, params))
        return FakeResult(self.records)

    def session(self, **_: Any) -> FakeSession:
        return FakeSession(self)


def test_writer_loads_in_order_and_in_batches() -> None:
    driver = FakeDriver()
    papers = [make_stored_paper(str(n)) for n in range(1, 1102)]
    rows = build_rows(papers, {}, [make_claim("1")], WEIGHTS, RULES)

    counts = GraphWriter(driver).load(rows)  # type: ignore[arg-type]

    sent = [(query, len(params["rows"])) for query, params in driver.queries]
    assert sent == [
        (MERGE_STUDY_TYPES, 1),
        (MERGE_PAPERS, 500),
        (MERGE_PAPERS, 500),
        (MERGE_PAPERS, 101),
        (MERGE_CONCEPTS, 2),
        (MERGE_CLAIMS, 1),
    ]
    assert (counts.papers, counts.claims, counts.mentions) == (1101, 1, 0)
    assert MERGE_MENTIONS not in [query for query, _ in driver.queries]


def test_writer_loads_findings_stances_and_links_after_claims() -> None:
    driver = FakeDriver()
    rows = build_rows(
        [make_stored_paper("1")], {}, [make_claim("1", comparator="OCPs")], WEIGHTS, RULES
    )
    finding = {"finding_id": "pcos:k", "comparator_key": "txt:ocps"}
    rows = apply_concept_map(rows, ConceptMap(canonical={}, merges=[], added=[]), "pcos")
    rows = with_findings(
        rows,
        FindingRows(
            findings=[finding],
            stances=[{"finding_id": "pcos:k", "pmid": "1"}],
            supports=[{"source": "1:c0", "target": "2:c0"}],
            contradicts=[{"source": "1:c0", "target": "3:c0", "kind": "opposite"}],
        ),
    )

    counts = GraphWriter(driver).load(rows)  # type: ignore[arg-type]

    sent = [query for query, _ in driver.queries]
    assert sent[-7:] == [
        MERGE_CLAIM_COMPARATORS,
        MERGE_FINDINGS,
        MERGE_FINDING_COMPARATORS,
        MERGE_ABOUT,
        MERGE_STANCES,
        MERGE_SUPPORTS,
        MERGE_CONTRADICTS,
    ]
    assert (counts.findings, counts.stances, counts.supports, counts.contradicts) == (1, 1, 1, 1)


def test_clear_condition_deletes_findings_claims_papers_then_the_build() -> None:
    driver = FakeDriver()

    GraphWriter(driver).clear_condition("pcos")  # type: ignore[arg-type]
    GraphWriter(driver).remove_orphans()  # type: ignore[arg-type]

    queries = [query for query, _ in driver.session_runs]
    assert queries[:3] == [DELETE_FINDINGS, DELETE_CLAIMS, DELETE_PAPERS]
    assert "GraphBuild" in queries[3]
    assert queries[4] == DELETE_ORPHANS
    assert all(params.get("condition") == "pcos" for _, params in driver.session_runs[:4])


@pytest.mark.parametrize(("records", "expected"), [([], None), ([{"value": "abc"}], "abc")])
def test_stored_fingerprint(records: list[dict[str, Any]], expected: str | None) -> None:
    driver = FakeDriver(records)

    assert GraphWriter(driver).stored_fingerprint("pcos") == expected  # type: ignore[arg-type]
    assert driver.queries[0][1]["condition"] == "pcos"
