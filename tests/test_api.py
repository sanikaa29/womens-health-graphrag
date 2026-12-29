from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from backend.config import Settings, load_agent_config
from backend.evaluation.report import write_report
from backend.graph.queries import GraphUnavailableError
from backend.llm import LLMError
from backend.main import TRACE_HEADER, create_app
from backend.pipelines.agent_rag import AgentRAGPipeline
from backend.pipelines.schemas import HealthCheck, QueryResponse
from backend.pipelines.vector_rag import VectorRAGPipeline
from backend.prompts.loader import Prompt
from backend.retrieval.encoders import ModelNotCachedError
from backend.retrieval.retriever import RetrievalFilters, RetrieverError
from backend.retrieval.vector_index import VectorIndexError
from tests.test_eval_report import COVERAGE, SETTINGS, decisions, rows
from tests.test_graph_rag import (
    GRAPH_ANSWER,
    IR,
    MET_IR,
    METFORMIN,
    FakeQueries,
    candidate,
    make_graph_pipeline,
)
from tests.test_vector_rag import CHUNKS, FakeLLM, FakeRetriever

ANSWER = "Metformin lowered insulin resistance in a meta-analysis of trials [PMID:111]."


class FakePipeline:
    """The real pipeline over a fake retriever and LLM, with failures that can be injected."""

    def __init__(self) -> None:
        self.retriever = FakeRetriever(CHUNKS)
        self.llm = FakeLLM(ANSWER)
        self.inner = VectorRAGPipeline(
            retriever=self.retriever,
            llm=self.llm,
            prompt=Prompt(name="answer", version="v1", text="R"),
        )
        self.error: Exception | None = None
        self.health_checks: list[HealthCheck] | None = None
        self.runs: list[dict[str, Any]] = []
        self.warmed = self.closed = False

    def warm_up(self) -> None:
        self.warmed = True
        self.inner.warm_up()

    def close(self) -> None:
        self.closed = True

    def health(self, condition: str) -> list[HealthCheck]:
        return self.health_checks or self.inner.health(condition)

    def run(self, question: str, condition: str, **kwargs: Any) -> QueryResponse:
        self.runs.append({"question": question, "condition": condition, **kwargs})
        if self.error is not None:
            raise self.error
        return self.inner.run(question, condition, **kwargs)


class FakeGraphPipeline(FakePipeline):
    """The real graph pipeline over fake graph queries and the vector pipeline's fakes."""

    def __init__(self, vector: FakePipeline) -> None:
        super().__init__()
        self.queries = FakeQueries([candidate("pcos:tx:met>ir", METFORMIN, IR)], [MET_IR])
        self.inner = make_graph_pipeline(  # type: ignore[assignment]
            self.queries, FakeLLM(GRAPH_ANSWER), vector.retriever
        )


@pytest.fixture
def pipeline() -> FakePipeline:
    return FakePipeline()


@pytest.fixture
def graph(pipeline: FakePipeline) -> FakeGraphPipeline:
    return FakeGraphPipeline(pipeline)


def make_app(pipeline: FakePipeline, graph: Any, results_dir: Path | None = None) -> Any:
    def graph_factory(settings: Settings, vector: Any) -> Any:
        assert vector is pipeline
        if isinstance(graph, Exception):
            raise graph
        return graph

    def agent_factory(settings: Settings, vector: Any, graph: Any, error: str | None) -> Any:
        assert vector is pipeline
        return AgentRAGPipeline(
            vector=vector.inner,
            graph=graph.inner if graph is not None else None,
            config=load_agent_config(),
            graph_error=error,
        )

    return create_app(
        settings_factory=lambda: Settings(_env_file=None),
        pipeline_factory=lambda settings: pipeline,
        graph_pipeline_factory=graph_factory,
        agent_pipeline_factory=agent_factory,
        conditions_factory=lambda settings: {"pcos"},
        results_dir=results_dir or Path("/nonexistent/results"),
    )


@pytest.fixture
def client(pipeline: FakePipeline, graph: FakeGraphPipeline) -> Iterator[TestClient]:
    with TestClient(make_app(pipeline, graph), raise_server_exceptions=False) as test_client:
        yield test_client


def test_query_returns_a_cited_answer(client: TestClient, pipeline: FakePipeline) -> None:
    response = client.post("/query/rag", json={"question": "  Does metformin help in PCOS?  "})

    assert response.status_code == 200
    body = response.json()
    assert body["answer"] == ANSWER
    assert body["pipeline"] == "vector"
    assert [c["pmid"] for c in body["citations"]] == ["111"]
    assert body["disclaimer"] == "Research summary, not medical advice."
    assert body["trace_id"] == response.headers[TRACE_HEADER]
    assert pipeline.runs[0]["question"] == "Does metformin help in PCOS?"
    assert pipeline.runs[0]["condition"] == "pcos"
    assert pipeline.runs[0]["top_n"] == 8
    assert pipeline.runs[0]["filters"] is None


def test_query_options_are_passed_through(client: TestClient, pipeline: FakePipeline) -> None:
    response = client.post(
        "/query/rag",
        json={
            "question": "Does metformin help?",
            "condition": "pcos",
            "top_n": 3,
            "filters": {"year_from": 2015, "study_types": ["RCT"]},
        },
    )

    assert response.status_code == 200
    assert pipeline.runs[0]["top_n"] == 3
    assert pipeline.runs[0]["filters"] == RetrievalFilters(year_from=2015, study_types=["RCT"])


def test_models_are_loaded_once_at_startup_and_released(
    pipeline: FakePipeline, graph: FakeGraphPipeline
) -> None:
    with TestClient(make_app(pipeline, graph)):
        assert pipeline.warmed and graph.warmed
        assert not pipeline.closed and not graph.closed
    assert pipeline.closed and graph.closed


@pytest.mark.parametrize(
    "body",
    [
        {"question": "Why?"},
        {"question": "    a    "},
        {"question": "x" * 501},
        {},
        {"question": "Does metformin help?", "top_n": 0},
        {"question": "Does metformin help?", "top_n": 21},
        {"question": "Does metformin help?", "filters": {"year_from": 2024, "year_to": 2020}},
        {"question": "Does metformin help?", "unexpected": True},
        {"question": "Does metformin help?", "condition": "endometriosis"},
    ],
)
def test_bad_input_is_422(client: TestClient, pipeline: FakePipeline, body: dict[str, Any]) -> None:
    response = client.post("/query/rag", json=body)

    assert response.status_code == 422
    assert TRACE_HEADER in response.headers
    assert pipeline.runs == []


def test_question_length_limits_are_inclusive(client: TestClient) -> None:
    assert client.post("/query/rag", json={"question": "x" * 5}).status_code == 200
    assert client.post("/query/rag", json={"question": "x" * 500}).status_code == 200


def test_unknown_condition_names_the_known_ones(client: TestClient) -> None:
    response = client.post("/query/rag", json={"question": "Does it help?", "condition": "x"})
    assert "known: pcos" in response.json()["detail"]


@pytest.mark.parametrize(
    "error",
    [
        VectorIndexError("Pinecone query timed out 5 times"),
        LLMError("Gemini returned HTTP 503: overloaded"),
        ModelNotCachedError("test/cross is not in the local Hugging Face cache"),
        RetrieverError("no chunk store for pcos"),
    ],
)
def test_service_failures_are_503_with_a_clear_message(
    client: TestClient, pipeline: FakePipeline, error: Exception
) -> None:
    pipeline.error = error

    response = client.post("/query/rag", json={"question": "Does metformin help?"})

    assert response.status_code == 503
    body = response.json()
    assert body["detail"] == f"A service is unavailable: {error}"
    assert body["trace_id"] == response.headers[TRACE_HEADER]


def test_unexpected_errors_are_500_without_internals(
    client: TestClient, pipeline: FakePipeline, caplog: pytest.LogCaptureFixture
) -> None:
    pipeline.error = KeyError("secret-internal-detail")

    response = client.post("/query/rag", json={"question": "Does metformin help?"})

    assert response.status_code == 500
    assert response.json() == {
        "detail": "Internal error",
        "trace_id": response.headers[TRACE_HEADER],
    }
    assert "secret-internal-detail" not in response.text
    assert "Traceback" not in response.text
    assert "secret-internal-detail" in caplog.text


def test_every_response_has_a_trace_id(client: TestClient) -> None:
    first = client.get("/health").headers[TRACE_HEADER]
    second = client.get("/health").headers[TRACE_HEADER]
    assert len(first) == 32
    assert first != second


def test_a_valid_incoming_trace_id_is_kept(client: TestClient) -> None:
    response = client.post(
        "/query/rag", json={"question": "Does metformin help?"}, headers={TRACE_HEADER: "abc-123"}
    )
    assert response.headers[TRACE_HEADER] == "abc-123"
    assert response.json()["trace_id"] == "abc-123"


@pytest.mark.parametrize("incoming", ["x" * 65, "bad id", "<script>"])
def test_an_invalid_incoming_trace_id_is_replaced(client: TestClient, incoming: str) -> None:
    response = client.get("/health", headers={TRACE_HEADER: incoming})
    assert response.headers[TRACE_HEADER] != incoming


def test_health_ok(client: TestClient) -> None:
    response = client.get("/health")

    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert [check["name"] for check in body["checks"]] == ["store", "pinecone", "models", "neo4j"]


def test_health_unavailable_is_503(client: TestClient, pipeline: FakePipeline) -> None:
    pipeline.health_checks = [
        HealthCheck(name="store", ok=True, detail="1,890 papers"),
        HealthCheck(name="pinecone", ok=False, detail="Pinecone did not respond in time"),
        HealthCheck(name="models", ok=True, detail="loaded"),
    ]

    response = client.get("/health")

    assert response.status_code == 503
    assert response.json()["status"] == "unavailable"


def test_cors_allows_the_frontend(client: TestClient) -> None:
    response = client.options(
        "/query/rag",
        headers={
            "Origin": "http://localhost:5173",
            "Access-Control-Request-Method": "POST",
            "Access-Control-Request-Headers": "content-type",
        },
    )
    assert response.status_code == 200
    assert response.headers["access-control-allow-origin"] == "http://localhost:5173"

    simple = client.get("/health", headers={"Origin": "http://localhost:5173"})
    assert TRACE_HEADER in simple.headers["access-control-expose-headers"]


def test_cors_refuses_other_origins(client: TestClient) -> None:
    response = client.get("/health", headers={"Origin": "http://evil.test"})
    assert "access-control-allow-origin" not in response.headers


def test_startup_failure_is_reported(caplog: pytest.LogCaptureFixture) -> None:
    def failing_factory(settings: Settings) -> FakePipeline:
        raise ModelNotCachedError("test/cross is not in the local Hugging Face cache")

    app = create_app(
        settings_factory=lambda: Settings(_env_file=None),
        pipeline_factory=failing_factory,
        graph_pipeline_factory=lambda settings, vector: vector,
        conditions_factory=lambda settings: {"pcos"},
    )
    with pytest.raises(RuntimeError, match="startup failed: test/cross is not"), TestClient(app):
        pass
    assert "startup failed" in caplog.text


def test_graphrag_returns_findings_with_grades(
    client: TestClient, graph: FakeGraphPipeline
) -> None:
    response = client.post("/query/graphrag", json={"question": "Does metformin help in PCOS?"})

    assert response.status_code == 200
    body = response.json()
    assert body["pipeline"] == "graph"
    assert body["answer"] == GRAPH_ANSWER
    assert [f["grade"] for f in body["findings"]] == ["Conflicting"]
    assert [p["pmid"] for p in body["findings"][0]["contradicting"]] == ["555"]
    assert [p["pmid"] for p in body["findings"][0]["mixed"]] == ["666"]
    assert {node["kind"] for node in body["graph"]["nodes"]} == {"finding", "concept", "paper"}
    assert body["trace_id"] == response.headers[TRACE_HEADER]
    assert graph.runs[0]["top_n"] == 8


def test_vector_answers_carry_no_graph_fields(client: TestClient) -> None:
    body = client.post("/query/rag", json={"question": "Does metformin help?"}).json()

    assert body["findings"] is None
    assert body["graph"] is None
    assert body["timings"]["graph_ms"] is None


def test_graphrag_validates_the_request_like_rag(
    client: TestClient, graph: FakeGraphPipeline
) -> None:
    assert client.post("/query/graphrag", json={"question": "Why?"}).status_code == 422
    response = client.post("/query/graphrag", json={"question": "Does it help?", "condition": "x"})
    assert response.status_code == 422
    assert graph.runs == []


def test_neo4j_down_fails_graphrag_only(client: TestClient, graph: FakeGraphPipeline) -> None:
    graph.queries.error = GraphUnavailableError("Neo4j is unavailable: connection refused")

    down = client.post("/query/graphrag", json={"question": "Does metformin help?"})
    up = client.post("/query/rag", json={"question": "Does metformin help?"})

    assert down.status_code == 503
    assert down.json()["detail"] == (
        "A service is unavailable: Neo4j is unavailable: connection refused"
    )
    assert up.status_code == 200


def test_health_is_degraded_when_only_neo4j_is_down(
    client: TestClient, graph: FakeGraphPipeline
) -> None:
    graph.queries.error = GraphUnavailableError("Neo4j is unavailable: connection refused")

    response = client.get("/health")

    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "degraded"
    assert body["checks"][-1] == {
        "name": "neo4j",
        "ok": False,
        "detail": "Neo4j is unavailable: connection refused",
    }


def test_a_graph_pipeline_that_cannot_start_leaves_rag_serving(
    pipeline: FakePipeline, caplog: pytest.LogCaptureFixture
) -> None:
    app = make_app(pipeline, GraphUnavailableError("NEO4J_PASSWORD is not set"))
    with TestClient(app) as client:
        assert client.post("/query/rag", json={"question": "Does it help?"}).status_code == 200
        graphrag = client.post("/query/graphrag", json={"question": "Does it help?"})
        health = client.get("/health")

    assert graphrag.status_code == 503
    assert graphrag.json()["detail"] == (
        "The graph pipeline is unavailable: NEO4J_PASSWORD is not set"
    )
    assert health.status_code == 200
    assert health.json()["status"] == "degraded"
    assert "graph pipeline unavailable" in caplog.text


def test_agent_answers_with_its_route_and_trace(client: TestClient) -> None:
    response = client.post(
        "/query/agent", json={"question": "Does metformin improve insulin resistance in PCOS?"}
    )

    assert response.status_code == 200
    body = response.json()
    assert body["pipeline"] == "agent"
    assert body["route"] == "graph"
    assert [step["node"] for step in body["agent_trace"]] == [
        "safety",
        "classify",
        "plan",
        "retrieve",
        "graph_lookup",
        "route",
        "synthesize",
    ]
    assert body["agent_trace"][5]["reason"] == (
        "finding Metformin -> Insulin Resistance: 3 papers, Conflicting"
    )
    # The agent answers with the vector pipeline's LLM client, which the real app shares.
    assert body["answer"] == ANSWER
    assert body["prompt_version"] == "answer_graph_v1"
    assert body["findings"][0]["grade"] == "Conflicting"
    assert body["trace_id"] == response.headers[TRACE_HEADER]


def test_agent_refuses_personal_requests(client: TestClient) -> None:
    body = client.post(
        "/query/agent", json={"question": "I have PCOS, should I take metformin?"}
    ).json()

    assert body["route"] == "safety"
    assert "research tool" in body["answer"]
    assert body["usage"]["input_tokens"] == 0


def test_other_pipelines_carry_no_route_or_trace(client: TestClient) -> None:
    for path in ("/query/rag", "/query/graphrag"):
        body = client.post(path, json={"question": "Does metformin help?"}).json()
        assert body["route"] is None
        assert body["agent_trace"] is None


def test_agent_answers_on_the_vector_route_when_neo4j_is_down(
    client: TestClient, graph: FakeGraphPipeline
) -> None:
    graph.queries.error = GraphUnavailableError("Neo4j is unavailable: connection refused")

    response = client.post(
        "/query/agent", json={"question": "Does metformin improve insulin resistance in PCOS?"}
    )

    assert response.status_code == 200
    body = response.json()
    assert body["route"] == "vector"
    assert body["answer"] == ANSWER
    assert body["agent_trace"][4]["decision"] == "unavailable"
    assert body["warnings"][0].startswith("Graph unavailable, answered from vector search")


def test_agent_answers_when_the_graph_pipeline_could_not_start(pipeline: FakePipeline) -> None:
    app = make_app(pipeline, GraphUnavailableError("NEO4J_PASSWORD is not set"))
    with TestClient(app) as client:
        body = client.post("/query/agent", json={"question": "Does metformin help?"}).json()

    assert body["route"] == "vector"
    assert body["agent_trace"][4]["reason"] == "NEO4J_PASSWORD is not set"


def test_evaluation_runs_are_listed_and_read_from_the_results_folder(
    pipeline: FakePipeline, graph: FakeGraphPipeline, tmp_path: Path
) -> None:
    write_report(tmp_path / "pilot_2026-12-24", rows(), SETTINGS, decisions(), COVERAGE)
    (tmp_path / "old_run").mkdir()
    (tmp_path / "old_run" / "summary.md").write_text("# before summary.json")

    with TestClient(make_app(pipeline, graph, tmp_path)) as client:
        runs = client.get("/evaluations").json()
        run = client.get("/evaluations/pilot_2026-12-24")
        missing = client.get("/evaluations/old_run")
        hidden = client.get("/evaluations/..%2Fsecrets")

    assert [r["name"] for r in runs] == ["pilot_2026-12-24"]
    assert run.status_code == 200
    assert run.json()["summary"]["settings"]["date"] == SETTINGS.date
    assert run.json()["per_question"][0]["question_id"] == "q01"
    assert missing.status_code == 404
    assert hidden.status_code in (404, 422)
