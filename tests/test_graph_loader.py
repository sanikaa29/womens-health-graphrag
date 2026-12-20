import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest

from backend.claims.models import Claim, EntityLink, ExtractionMeta
from backend.graph.loader import (
    BATCH_SIZE,
    DELETE_CLAIMS,
    DELETE_ORPHANS,
    DELETE_PAPERS,
    MERGE_CLAIMS,
    MERGE_CONCEPTS,
    MERGE_MENTIONS,
    MERGE_PAPERS,
    MERGE_STUDY_TYPES,
    GraphWriter,
    batches,
    build_rows,
    fingerprint,
    group_entities,
    read_finished_claims,
    resolve_concept,
)
from tests.factories import make_entity, make_stored_paper
from tests.fake_llm import claim_item

MODEL, PROMPT = "gemini-test", "extract_claims_v2"
WEIGHTS = {"Randomized Controlled Trial": 0.8, "default": 0.3}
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
GENE_10 = make_entity("10", ["NAT2"], pmid="1", type="Gene", concept_name="NAT2")
CHROMOSOME_10 = make_entity("10", ["chromosome 10"], pmid="1", type="Chromosome")


def test_linked_text_resolves_to_a_typed_entity_concept() -> None:
    link = EntityLink(identifier="MESH:D008687", concept_name="Metformin")

    concept = resolve_concept("metformin 1500 mg", link, [METFORMIN, GENE_10])

    assert concept.key == "ent:Chemical:MESH:D008687"
    assert (concept.name, concept.type, concept.identifier) == (
        "Metformin",
        "Chemical",
        "MESH:D008687",
    )


def test_identifier_shared_by_two_types_is_resolved_from_the_text() -> None:
    link = EntityLink(identifier="10", concept_name=None)

    gene = resolve_concept("NAT2 expression", link, [GENE_10, CHROMOSOME_10])
    chromosome = resolve_concept("chromosome 10 deletion", link, [GENE_10, CHROMOSOME_10])

    assert (gene.key, chromosome.key) == ("ent:Gene:10", "ent:Chromosome:10")


def test_entity_without_concept_name_uses_its_name() -> None:
    link = EntityLink(identifier="10", concept_name=None)

    assert resolve_concept("chromosome 10", link, [CHROMOSOME_10]).name == "chromosome 10"


@pytest.mark.parametrize("link", [None, EntityLink(identifier="unknown", concept_name="X")])
def test_unlinked_text_becomes_a_text_concept(link: EntityLink | None) -> None:
    concept = resolve_concept(" Body mass index. ", link, [METFORMIN])

    assert concept.key == "txt:body mass index"
    assert (concept.name, concept.type, concept.identifier) == ("Body mass index.", "Text", None)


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

    rows = build_rows(papers, entities, claims, WEIGHTS)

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
    rows = build_rows(papers, {}, [make_claim("1")], WEIGHTS)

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


def test_clear_condition_deletes_claims_then_papers_then_the_build() -> None:
    driver = FakeDriver()

    GraphWriter(driver).clear_condition("pcos")  # type: ignore[arg-type]
    GraphWriter(driver).remove_orphans()  # type: ignore[arg-type]

    queries = [query for query, _ in driver.session_runs]
    assert queries[:2] == [DELETE_CLAIMS, DELETE_PAPERS]
    assert "GraphBuild" in queries[2]
    assert queries[3] == DELETE_ORPHANS
    assert all(params.get("condition") == "pcos" for _, params in driver.session_runs[:3])


@pytest.mark.parametrize(("records", "expected"), [([], None), ([{"value": "abc"}], "abc")])
def test_stored_fingerprint(records: list[dict[str, Any]], expected: str | None) -> None:
    driver = FakeDriver(records)

    assert GraphWriter(driver).stored_fingerprint("pcos") == expected  # type: ignore[arg-type]
    assert driver.queries[0][1]["condition"] == "pcos"
