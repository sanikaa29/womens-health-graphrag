from collections.abc import Iterator
from typing import Any

import pytest
from fastapi.testclient import TestClient

from backend.config import Settings
from backend.llm import LLMError
from backend.main import TRACE_HEADER, create_app
from backend.pipelines.schemas import HealthCheck, QueryResponse
from backend.pipelines.vector_rag import VectorRAGPipeline
from backend.prompts.loader import Prompt
from backend.retrieval.encoders import ModelNotCachedError
from backend.retrieval.retriever import RetrievalFilters, RetrieverError
from backend.retrieval.vector_index import VectorIndexError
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


@pytest.fixture
def pipeline() -> FakePipeline:
    return FakePipeline()


@pytest.fixture
def client(pipeline: FakePipeline) -> Iterator[TestClient]:
    app = create_app(
        settings_factory=lambda: Settings(_env_file=None),
        pipeline_factory=lambda settings: pipeline,
        conditions_factory=lambda settings: {"pcos"},
    )
    with TestClient(app, raise_server_exceptions=False) as test_client:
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


def test_models_are_loaded_once_at_startup_and_released(pipeline: FakePipeline) -> None:
    app = create_app(
        settings_factory=lambda: Settings(_env_file=None),
        pipeline_factory=lambda settings: pipeline,
        conditions_factory=lambda settings: {"pcos"},
    )
    with TestClient(app):
        assert pipeline.warmed
        assert not pipeline.closed
    assert pipeline.closed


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
    assert [check["name"] for check in body["checks"]] == ["store", "pinecone", "models"]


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
        conditions_factory=lambda settings: {"pcos"},
    )
    with pytest.raises(RuntimeError, match="startup failed: test/cross is not"), TestClient(app):
        pass
    assert "startup failed" in caplog.text
