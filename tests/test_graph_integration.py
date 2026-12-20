from collections.abc import Iterator

import pytest
from neo4j import Driver

from backend.claims.models import EntityLink
from backend.config import get_settings
from backend.graph.loader import GraphWriter, build_rows, group_entities
from backend.graph.schema import ensure_schema
from backend.graph.summary import summarize_graph
from ingestion.s07_build_graph import build_graph, connect
from tests.factories import make_entity, make_stored_paper
from tests.test_graph_loader import make_claim

pytestmark = pytest.mark.integration

# Identifiers that cannot match real PubMed or PubTator3 records, so the test never touches
# the condition's own nodes.
CONDITION = "integration_test"
STUDY_TYPE = "Integration Test Study"


def fixture_rows():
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
    ]
    return build_rows(papers, group_entities([*drug, women]), claims, {"default": 0.3})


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

    counts = build_graph(writer, CONDITION, fixture_rows(), "first", force=False)
    skipped = build_graph(writer, CONDITION, fixture_rows(), "first", force=False)
    rebuilt = build_graph(writer, CONDITION, fixture_rows(), "second", force=False)

    assert counts is not None and rebuilt is not None
    assert skipped is None
    assert count(driver, "MATCH (p:Paper {condition: $condition}) RETURN count(p) AS n") == 3
    assert (
        count(
            driver,
            "MATCH (:Paper {condition: $condition})-[:MAKES_CLAIM]->(c:Claim) RETURN count(c) AS n",
        )
        == 3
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
        "MATCH (p:Paper {condition: $condition})-[:MAKES_CLAIM]->(c:Claim) "
        "WHERE c.claim_type = 'treatment_effect' "
        "RETURN collect(DISTINCT c.finding_key) AS keys, count(DISTINCT p) AS papers",
        condition=CONDITION,
    ).records[0]
    assert finding["keys"] == ["tx:ent:Chemical:TEST:DRUG>txt:test score"]
    assert finding["papers"] == 2

    summary = summarize_graph(driver, CONDITION)
    assert (summary.papers, summary.papers_with_claims) == (3, 2)
    assert summary.shared_findings == 1


def test_clearing_the_condition_leaves_no_fixture_nodes(driver: Driver) -> None:
    writer = GraphWriter(driver)
    build_graph(writer, CONDITION, fixture_rows(), "first", force=True)

    writer.clear_condition(CONDITION)
    writer.remove_orphans()

    assert count(driver, "MATCH (p:Paper {condition: $condition}) RETURN count(p) AS n") == 0
    assert (
        count(
            driver,
            "MATCH (k:Concept) WHERE k.key STARTS WITH 'ent:Chemical:TEST:' "
            "OR k.key = 'txt:test score' RETURN count(k) AS n",
        )
        == 0
    )
    assert count(driver, f"MATCH (t:StudyType {{name: '{STUDY_TYPE}'}}) RETURN count(t) AS n") == 0
