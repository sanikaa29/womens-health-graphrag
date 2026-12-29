from collections.abc import Callable, Iterator
from contextlib import contextmanager
from typing import Any

from backend.config import Settings
from backend.pipelines.schemas import QueryResponse


class QueryTrace:
    """The root run of one traced query, or nothing when tracing is off."""

    def __init__(self, run: Any | None = None) -> None:
        self.run = run

    def finish(self, response: QueryResponse) -> None:
        if self.run is None:
            return
        route = response.route or response.pipeline
        self.run.add_tags([f"route:{route}"])
        self.run.add_metadata({"route": route})
        self.run.add_outputs(
            {
                "answer": response.answer,
                "insufficient_evidence": response.insufficient_evidence,
                "citations": [citation.pmid for citation in response.citations],
            }
        )


class Tracer:
    """LangSmith tracing of API queries, off unless LANGSMITH_TRACING is true. Each query is one
    trace tagged with its pipeline, route and trace id; LangGraph nodes and Gemini calls made
    while it runs are recorded under it. Only the question, prompts, answers, token counts and
    model names are sent, never keys or settings."""

    def __init__(
        self, settings: Settings, client_factory: Callable[..., Any] | None = None
    ) -> None:
        self.enabled = settings.langsmith_tracing
        self.project = settings.langsmith_project
        self._client: Any = None
        if not self.enabled:
            return
        if settings.langsmith_api_key is None:
            raise ValueError("LANGSMITH_TRACING is true but LANGSMITH_API_KEY is not set in .env")
        if client_factory is None:
            from langsmith import Client

            client_factory = Client
        self._client = client_factory(
            api_key=settings.langsmith_api_key.get_secret_value(),
            api_url=settings.langsmith_endpoint,
        )

    @contextmanager
    def query(self, pipeline: str, trace_id: str, question: str) -> Iterator[QueryTrace]:
        if not self.enabled:
            yield QueryTrace()
            return
        from langsmith import trace, tracing_context

        with (
            tracing_context(enabled=True, client=self._client, project_name=self.project),
            trace(
                name=f"{pipeline} query",
                run_type="chain",
                inputs={"question": question},
                tags=[f"pipeline:{pipeline}", f"trace_id:{trace_id}"],
                metadata={"pipeline": pipeline, "trace_id": trace_id},
            ) as run,
        ):
            yield QueryTrace(run)
