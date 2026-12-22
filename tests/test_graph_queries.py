from collections.abc import Callable
from typing import Any

import pytest
from neo4j.exceptions import AuthError, Neo4jError, ServiceUnavailable

from backend.config import Settings
from backend.graph.queries import (
    CANDIDATES,
    CONCEPT_NAMES,
    DETAILS,
    GraphUnavailableError,
    Neo4jGraphQueries,
    build_graph_queries,
    condition_concept_key,
    open_driver,
)


class FakeRecord:
    def __init__(self, data: dict[str, Any]) -> None:
        self._data = data

    def data(self) -> dict[str, Any]:
        return self._data


class FakeTransaction:
    def __init__(self, driver: "FakeDriver") -> None:
        self._driver = driver

    def run(self, query: str, parameters: dict[str, Any]) -> list[FakeRecord]:
        self._driver.runs.append((query, parameters))
        return [FakeRecord(row) for row in self._driver.rows]


class FakeSession:
    def __init__(self, driver: "FakeDriver") -> None:
        self._driver = driver

    def __enter__(self) -> "FakeSession":
        return self

    def __exit__(self, *args: object) -> None:
        pass

    def execute_read(self, work: Callable[[FakeTransaction], Any]) -> Any:
        self._driver.timeouts.append(getattr(work, "timeout", None))
        if self._driver.error is not None:
            raise self._driver.error
        return work(FakeTransaction(self._driver))


class FakeDriver:
    def __init__(self, rows: list[dict[str, Any]] | None = None) -> None:
        self.rows = rows or []
        self.runs: list[tuple[str, dict[str, Any]]] = []
        self.timeouts: list[float | None] = []
        self.databases: list[str | None] = []
        self.error: Exception | None = None
        self.closed = False

    def session(self, database: str | None = None) -> FakeSession:
        self.databases.append(database)
        return FakeSession(self)

    def close(self) -> None:
        self.closed = True


def queries(driver: FakeDriver) -> Neo4jGraphQueries:
    return Neo4jGraphQueries(driver, timeout=2.5)  # type: ignore[arg-type]


DETAIL_ROW = {
    "position": 0,
    "finding": {
        "finding_id": "pcos:tx:a>b",
        "claim_type": "treatment_effect",
        "grade": "Conflicting",
        "agreement": 0.62,
        "direction": 1,
        "papers": 2,
        "weight_positive": 1.25,
        "weight_null": 0.5,
        "weight_negative": 0.0,
        "weight_mixed": 0.0,
        "key": "tx:a>b",
    },
    "subject": {"key": "txt:a", "name": "A"},
    "outcome": {"key": "txt:b", "name": "B"},
    "comparator": None,
    "papers": [
        {
            "pmid": "1",
            "title": "T1",
            "journal": None,
            "year": 2020,
            "study_type": "Meta-Analysis",
            "stance": "+1",
            "weight": 1.25,
            "claims": 2,
            "claim_id": "1:c0",
            "quote": "A improved B.",
            "sentence_id": "1:s4",
            "effect_size": "OR 2.1",
            "significant": True,
        },
        {
            "pmid": "2",
            "title": "T2",
            "journal": "J",
            "year": None,
            "study_type": "Cohort",
            "stance": "mixed",
            "weight": 0.5,
            "claims": 2,
            "claim_id": "2:c1",
            "quote": "Mixed.",
            "sentence_id": "2:s2",
            "effect_size": None,
            "significant": None,
        },
    ],
    "links": [
        {
            "relation": "supports",
            "kind": None,
            "source_claim": "1:c0",
            "source_pmid": "1",
            "target_claim": "2:c1",
            "target_pmid": "2",
        }
    ],
}


def test_reads_run_in_read_transactions_with_a_timeout() -> None:
    driver = FakeDriver([{"key": "txt:a", "name": "A", "aliases": ["a1"]}])

    names = queries(driver).concept_names("pcos")

    assert [(n.key, n.aliases) for n in names] == [("txt:a", ["a1"])]
    assert driver.runs == [(CONCEPT_NAMES, {"condition": "pcos"})]
    assert driver.timeouts == [2.5]


def test_candidates_pass_concepts_and_seed_papers() -> None:
    row = {
        "finding_id": "pcos:tx:a>b",
        "subject_key": "txt:a",
        "outcome_key": "txt:b",
        "comparator_key": None,
        "papers": 3,
        "seed_pmids": ["9"],
    }
    driver = FakeDriver([row])

    [found] = queries(driver).candidates("pcos", ("txt:a",), ("9",))

    assert found.seed_pmids == ["9"]
    assert driver.runs == [(CANDIDATES, {"condition": "pcos", "keys": ["txt:a"], "pmids": ["9"]})]


def test_details_carry_stances_quotes_and_links() -> None:
    driver = FakeDriver([DETAIL_ROW])

    [detail] = queries(driver).details(["pcos:tx:a>b"])

    assert driver.runs == [(DETAILS, {"ids": ["pcos:tx:a>b"]})]
    assert (detail.grade, detail.agreement, detail.direction) == ("Conflicting", 0.62, 1)
    assert [(p.pmid, p.stance) for p in detail.evidence] == [("1", 1), ("2", "mixed")]
    assert detail.evidence[0].effect_size == "OR 2.1"
    assert detail.evidence[0].sentence_id == "1:s4"
    assert detail.comparator is None
    assert detail.links[0].relation == "supports"


def test_no_finding_ids_need_no_query() -> None:
    driver = FakeDriver()
    assert queries(driver).details([]) == []
    assert driver.runs == []


@pytest.mark.parametrize(
    ("error", "message"),
    [
        (ServiceUnavailable("Couldn't connect to localhost:7687"), "Neo4j is unavailable"),
        (AuthError("The client is unauthorized"), "Neo4j is unavailable"),
        (
            Neo4jError._hydrate_neo4j(
                code="Neo.ClientError.Transaction.TransactionTimedOutClientConfiguration",
                message="timed out",
            ),
            "Neo4j did not answer within 2.5 s",
        ),
    ],
)
def test_connection_failures_and_timeouts_become_unavailable(
    error: Exception, message: str
) -> None:
    driver = FakeDriver()
    driver.error = error

    with pytest.raises(GraphUnavailableError, match=message):
        queries(driver).check("pcos")


def test_other_query_errors_are_not_hidden() -> None:
    driver = FakeDriver()
    driver.error = Neo4jError._hydrate_neo4j(
        code="Neo.ClientError.Statement.SyntaxError", message="bad"
    )
    with pytest.raises(Neo4jError):
        queries(driver).check("pcos")


def test_condition_concept_is_its_mesh_disease() -> None:
    assert condition_concept_key("D011085") == "ent:Disease:MESH:D011085"


def test_a_missing_password_is_reported() -> None:
    with pytest.raises(GraphUnavailableError, match="NEO4J_PASSWORD"):
        open_driver(Settings(_env_file=None, neo4j_password=None))


def test_built_queries_use_the_configured_timeout() -> None:
    driver = FakeDriver([{"findings": 7}])
    built = build_graph_queries(
        Settings(_env_file=None, graph_query_timeout=1.5),
        driver_factory=lambda settings: driver,  # type: ignore[arg-type,return-value]
    )

    assert built.check("pcos") == 7
    assert driver.timeouts == [1.5]
    built.close()
    assert driver.closed
