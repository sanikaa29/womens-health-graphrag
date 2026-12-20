from typing import Any

from backend.graph.schema import SCHEMA_STATEMENTS, ensure_schema


class RecordingDriver:
    def __init__(self) -> None:
        self.queries: list[tuple[str, dict[str, Any]]] = []

    def execute_query(self, query: str, **params: Any) -> None:
        self.queries.append((query, params))


def test_constraints_and_indexes() -> None:
    text = "\n".join(SCHEMA_STATEMENTS)

    for label, prop in [
        ("Paper", "pmid"),
        ("Claim", "claim_id"),
        ("Concept", "key"),
        ("StudyType", "name"),
        ("GraphBuild", "condition"),
    ]:
        assert f"FOR (n:{label}) REQUIRE n.{prop} IS UNIQUE" in text
    assert "FOR (n:Claim) ON (n.finding_key)" in text
    assert "FOR (n:Paper) ON (n.year)" in text
    assert all("IF NOT EXISTS" in statement for statement in SCHEMA_STATEMENTS)


def test_ensure_schema_runs_every_statement() -> None:
    driver = RecordingDriver()

    ensure_schema(driver, database="neo4j")  # type: ignore[arg-type]

    assert [query for query, _ in driver.queries] == list(SCHEMA_STATEMENTS)
    assert all(params == {"database_": "neo4j"} for _, params in driver.queries)
