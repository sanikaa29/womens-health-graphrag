from collections.abc import Iterator

import pytest
from neo4j import Driver

from backend.claims.models import EntityLink
from backend.config import (
    get_settings,
    load_concept_overrides,
    load_grading_config,
    load_normalization_config,
)
from backend.graph.loader import GraphRows, GraphWriter, group_entities
from backend.graph.queries import Neo4jGraphQueries, match_concepts
from backend.graph.schema import ensure_schema
from backend.graph.summary import summarize_graph
from ingestion.s07_build_graph import GraphRules, build_graph, connect, graph_rows
from tests.factories import make_entity, make_stored_paper
from tests.test_graph_loader import make_claim

pytestmark = pytest.mark.integration

# Identifiers that cannot match real PubMed or PubTator3 records, so the test never touches
# the condition's own nodes.
CONDITION = "integration_test"
STUDY_TYPE = "Integration Test Study"


RULES = GraphRules(
    normalization=load_normalization_config(),
    overrides=load_concept_overrides(),
    grading=load_grading_config(),
    embedding_model="none",
)


def no_embeddings(names: object) -> dict[str, object]:
    raise AssertionError(f"the fixture should need no embeddings: {names}")


def fixture_rows() -> GraphRows:
    papers = [
        make_stored_paper(pmid, study_type=STUDY_TYPE).model_copy(update={"condition": CONDITION})
        for pmid in ("test-1", "test-2", "test-3")
    ]
    drug = [make_entity("TEST:DRUG", ["testamin"], pmid=p.pmid) for p in papers]
    women = make_entity("TEST:HUMAN", ["women"], pmid="test-1", type="Species")
    link = EntityLink(identifier="TEST:DRUG", concept_name=None)
    claims = [
        make_claim("test-1", subject="testamin", outcome="test score", subject_entity=link),
        make_claim("test-2", subject="testamin", outcome="Test score.", subject_entity=link),
        make_claim(
            "test-2",
            1,
            claim_type="association",
            subject="test score",
            outcome="testamin",
            direction="no_association",
            outcome_entity=link,
        ),
        make_claim("test-3", subject="testamin", outcome="test scores", direction="no_difference"),
        make_claim("test-3", 1, subject="testamin", outcome="test score", comparator="otheramin"),
    ]
    entities = group_entities([*drug, women])
    return graph_rows(
        CONDITION, papers, entities, claims, {"default": 0.3}, {}, RULES, no_embeddings
    )


@pytest.fixture
def driver() -> Iterator[Driver]:
    with connect(get_settings()) as opened:
        ensure_schema(opened)
        writer = GraphWriter(opened)
        writer.clear_condition(CONDITION)
        writer.remove_orphans()
        yield opened
        writer.clear_condition(CONDITION)
        writer.remove_orphans()


def count(driver: Driver, query: str) -> int:
    return driver.execute_query(query, condition=CONDITION).records[0]["n"]


def test_loads_a_fixture_into_neo4j(driver: Driver) -> None:
    writer = GraphWriter(driver)

    counts = build_graph(writer, CONDITION, fixture_rows, "first", force=False)
    skipped = build_graph(writer, CONDITION, fixture_rows, "first", force=False)
    rebuilt = build_graph(writer, CONDITION, fixture_rows, "second", force=False)

    assert counts is not None and rebuilt is not None
    assert skipped is None
    assert count(driver, "MATCH (p:Paper {condition: $condition}) RETURN count(p) AS n") == 3
    assert (
        count(
            driver,
            "MATCH (:Paper {condition: $condition})-[:MAKES_CLAIM]->(c:Claim) RETURN count(c) AS n",
        )
        == 5
    )
    assert (
        count(
            driver,
            "MATCH (:Paper {condition: $condition})-[:MENTIONS]->(k:Concept) "
            "RETURN count(DISTINCT k) AS n",
        )
        == 1
    )
    assert (
        count(
            driver,
            "MATCH (p:Paper {condition: $condition})-[:IS_TYPE]->(:StudyType) RETURN count(p) AS n",
        )
        == 3
    )
    finding = driver.execute_query(
        "MATCH (f:Finding {condition: $condition, key: $key})-[:SUBJECT]->(s:Concept) "
        "MATCH (p:Paper)-[st:STANCE]->(f) "
        "RETURN s.key AS subject, f.papers AS papers, f.grade AS grade, "
        "collect(st.stance) AS stances, count {(:Claim)-[:ABOUT]->(f)} AS claims",
        condition=CONDITION,
        key="tx:ent:Chemical:TEST:DRUG>txt:test score",
    ).records[0]
    assert finding["subject"] == "ent:Chemical:TEST:DRUG"
    assert (finding["papers"], finding["claims"]) == (3, 3)
    assert sorted(finding["stances"]) == ["+1", "+1", "0"]
    assert finding["grade"] == "Conflicting"
    versus = driver.execute_query(
        "MATCH (f:Finding {condition: $condition})-[:COMPARATOR]->(k:Concept) "
        "RETURN f.key AS key, k.key AS comparator",
        condition=CONDITION,
    ).records
    assert [(r["key"], r["comparator"]) for r in versus] == [
        ("tx:ent:Chemical:TEST:DRUG>txt:test score|vs:txt:otheramin", "txt:otheramin")
    ]

    summary = summarize_graph(driver, CONDITION)
    assert (summary.papers, summary.papers_with_claims) == (3, 3)
    assert (summary.shared_before_merges, summary.shared_findings) == (1, 1)
    assert {c.name: c.count for c in summary.links} == {
        "SUPPORTS": 1,
        "CONTRADICTS null_vs_effect": 2,
    }
    assert summary.contested_findings[0].papers == 3


def test_graph_queries_read_the_fixture(driver: Driver) -> None:
    build_graph(GraphWriter(driver), CONDITION, fixture_rows, "queries", force=True)
    queries = Neo4jGraphQueries(driver, timeout=10)
    filler = frozenset(RULES.normalization.filler_words)

    names = queries.concept_names(CONDITION)
    matches = match_concepts("Does testamin change the test score?", names, filler)
    keys = [m.key for m in matches]
    candidates = queries.candidates(CONDITION, keys, ["test-3"])
    [detail] = queries.details(["integration_test:tx:ent:Chemical:TEST:DRUG>txt:test score"])

    assert sorted(keys) == ["ent:Chemical:TEST:DRUG", "txt:test score"]
    assert sorted((c.finding_id.split(":", 1)[1], c.papers, c.seed_pmids) for c in candidates) == [
        ("as:ent:Chemical:TEST:DRUG|txt:test score", 1, []),
        ("tx:ent:Chemical:TEST:DRUG>txt:test score", 3, ["test-3"]),
        ("tx:ent:Chemical:TEST:DRUG>txt:test score|vs:txt:otheramin", 1, ["test-3"]),
    ]
    assert (detail.grade, detail.papers) == ("Conflicting", 3)
    assert sorted(str(p.stance) for p in detail.evidence) == ["0", "1", "1"]
    assert all(p.quote and p.sentence_id for p in detail.evidence)
    assert {link.relation for link in detail.links} == {"supports", "contradicts"}
    assert queries.check(CONDITION) == 3


def test_clearing_the_condition_leaves_no_fixture_nodes(driver: Driver) -> None:
    writer = GraphWriter(driver)
    build_graph(writer, CONDITION, fixture_rows, "first", force=True)

    writer.clear_condition(CONDITION)
    writer.remove_orphans()

    assert count(driver, "MATCH (p:Paper {condition: $condition}) RETURN count(p) AS n") == 0
    assert count(driver, "MATCH (f:Finding {condition: $condition}) RETURN count(f) AS n") == 0
    assert (
        count(
            driver,
            "MATCH (k:Concept) WHERE k.key STARTS WITH 'ent:Chemical:TEST:' "
            "OR k.key IN ['txt:test score', 'txt:test scores', 'txt:otheramin'] "
            "RETURN count(k) AS n",
        )
        == 0
    )
    assert count(driver, f"MATCH (t:StudyType {{name: '{STUDY_TYPE}'}}) RETURN count(t) AS n") == 0
