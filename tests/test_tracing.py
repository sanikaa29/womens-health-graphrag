import os
from collections.abc import Iterator
from typing import Any

import pytest
from fastapi.testclient import TestClient
from langchain_core.tracers.langchain import wait_for_all_tracers
from langsmith import get_tracing_context
from langsmith.run_trees import RunTree
from pydantic import SecretStr

from backend.config import Settings, load_agent_config
from backend.evaluation import run_eval
from backend.llm import LLMClient, RateLimiter
from backend.main import TRACE_HEADER, create_app
from backend.pipelines.agent_rag import AgentRAGPipeline
from backend.tracing import Tracer
from tests.test_api import FakeGraphPipeline, FakePipeline
from tests.test_llm import API_KEY, FakeSession, gemini_reply

LANGSMITH_KEY = "ls-secret-key"


class FakeLangSmith:
    """Records the runs a LangSmith client would send."""

    otel_exporter = None

    def __init__(self, **kwargs: Any) -> None:
        self.created: list[dict[str, Any]] = []
        self.updated: list[dict[str, Any]] = []

    def create_run(self, **kwargs: Any) -> None:
        self.created.append(kwargs)

    def update_run(self, **kwargs: Any) -> None:
        self.updated.append(kwargs)

    def sent(self) -> str:
        return repr(self.created) + repr(self.updated)


def traced_settings(**overrides: Any) -> Settings:
    values: dict[str, Any] = {
        "langsmith_tracing": True,
        "langsmith_api_key": SecretStr(LANGSMITH_KEY),
        "google_api_key": SecretStr(API_KEY),
        "gemini_model": "gemini-test",
    }
    values.update(overrides)
    return Settings(_env_file=None, **values)


def app(settings: Settings, tracer: Tracer) -> Any:
    pipeline = FakePipeline()
    graph = FakeGraphPipeline(pipeline)
    return create_app(
        settings_factory=lambda: settings,
        pipeline_factory=lambda _settings: pipeline,
        graph_pipeline_factory=lambda _settings, _vector: graph,
        agent_pipeline_factory=lambda _settings, vector, graph_, error: AgentRAGPipeline(
            vector=vector.inner, graph=graph_.inner, config=load_agent_config(), graph_error=error
        ),
        conditions_factory=lambda _settings: {"pcos"},
        tracer_factory=lambda _settings: tracer,
    )


@pytest.fixture
def no_runs_posted(monkeypatch: pytest.MonkeyPatch) -> Iterator[list[str]]:
    posted: list[str] = []
    monkeypatch.setattr(RunTree, "post", lambda run, *a, **k: posted.append(run.name))
    monkeypatch.setattr(RunTree, "patch", lambda run, *a, **k: posted.append(run.name))
    yield posted


def test_tracing_off_makes_no_langsmith_calls(no_runs_posted: list[str]) -> None:
    def no_client(**kwargs: Any) -> Any:
        raise AssertionError("a LangSmith client was created")

    settings = traced_settings(langsmith_tracing=False)
    tracer = Tracer(settings, client_factory=no_client)
    llm = LLMClient(settings, session=FakeSession(gemini_reply()), limiter=RateLimiter(60))

    with TestClient(app(settings, tracer)) as client:
        response = client.post("/query/agent", json={"question": "Does metformin help PCOS?"})
    llm.generate("s", "p")
    wait_for_all_tracers()

    assert response.status_code == 200
    assert not tracer.enabled
    assert no_runs_posted == []


def test_tracing_on_tags_the_query_and_traces_agent_nodes() -> None:
    fake = FakeLangSmith()
    settings = traced_settings()
    tracer = Tracer(settings, client_factory=lambda **kwargs: fake)

    with TestClient(app(settings, tracer)) as client:
        response = client.post(
            "/query/agent", json={"question": "Does metformin improve insulin resistance in PCOS?"}
        )
    wait_for_all_tracers()

    trace_id = response.headers[TRACE_HEADER]
    [root] = [run for run in fake.created if run["name"] == "agent query"]
    assert set(root["tags"]) == {"pipeline:agent", f"trace_id:{trace_id}"}
    assert root["extra"]["metadata"]["trace_id"] == trace_id
    [finished] = [run for run in fake.updated if run["name"] == "agent query"]
    assert "route:graph" in finished["tags"]
    assert finished["outputs"]["answer"] == response.json()["answer"]
    nodes = {run["name"] for run in fake.created if run.get("parent_run_id")}
    assert {"safety", "classify", "plan", "retrieve", "graph_lookup", "route"} <= nodes
    assert LANGSMITH_KEY not in fake.sent()


def test_gemini_calls_are_traced_with_prompt_answer_tokens_and_model() -> None:
    fake = FakeLangSmith()
    settings = traced_settings()
    tracer = Tracer(settings, client_factory=lambda **kwargs: fake)
    llm = LLMClient(settings, session=FakeSession(gemini_reply()), limiter=RateLimiter(60))

    with tracer.query("vector", "t1", "Does metformin help?") as traced:
        llm.generate("system text", "prompt text")
        assert traced.run is not None

    [call] = [run for run in fake.created if run["name"] == "Gemini"]
    assert call["run_type"] == "llm"
    assert call["inputs"]["messages"] == [
        {"role": "system", "content": "system text"},
        {"role": "user", "content": "prompt text"},
    ]
    assert call["extra"]["metadata"]["ls_model_name"] == "gemini-test"
    [done] = [run for run in fake.updated if run["name"] == "Gemini"]
    assert done["outputs"]["output"] == "Answer [PMID:1]."
    assert done["outputs"]["usage_metadata"]["total_tokens"] == 1500
    assert API_KEY not in fake.sent() and LANGSMITH_KEY not in fake.sent()


def test_tracing_needs_a_key() -> None:
    with pytest.raises(ValueError, match="LANGSMITH_API_KEY is not set"):
        Tracer(traced_settings(langsmith_api_key=None))


def test_the_eval_runner_keeps_tracing_off(monkeypatch: pytest.MonkeyPatch, tmp_path: Any) -> None:
    monkeypatch.setenv("LANGSMITH_TRACING", "true")
    monkeypatch.setenv("LANGCHAIN_TRACING_V2", "true")
    monkeypatch.delenv("LANGCHAIN_TRACING", raising=False)
    monkeypatch.setattr(run_eval, "get_settings", traced_settings)
    monkeypatch.setattr(run_eval, "EvalCache", lambda: None)
    seen: dict[str, Any] = {}

    def scoring_stage(settings: Settings, *args: Any) -> None:
        seen.update(
            settings=settings.langsmith_tracing,
            context=get_tracing_context()["enabled"],
            env=(os.environ["LANGSMITH_TRACING"], os.environ["LANGCHAIN_TRACING_V2"]),
        )

    monkeypatch.setattr(run_eval, "scoring_stage", scoring_stage)

    run_eval.main(["--only-score", "--ids", "q01", "--allow-unreviewed", "--out", str(tmp_path)])

    assert seen == {"settings": False, "context": False, "env": ("false", "false")}
