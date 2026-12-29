import logging
import re
import uuid
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Protocol

from fastapi import FastAPI, HTTPException, Request, Response
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field
from starlette.concurrency import run_in_threadpool

from backend.config import PROCESSED_DIR, Settings, get_settings, load_conditions
from backend.evaluation.results import (
    RESULTS_DIR,
    EvaluationRun,
    InvalidRunNameError,
    RunInfo,
    RunNotFoundError,
    RunUnreadableError,
    list_runs,
    load_run,
)
from backend.graph.queries import GraphUnavailableError
from backend.llm import LLMError
from backend.pipelines.agent_rag import build_agent_pipeline
from backend.pipelines.graph_rag import build_graph_pipeline
from backend.pipelines.schemas import HealthCheck, HealthResponse, QueryResponse
from backend.pipelines.vector_rag import build_vector_pipeline
from backend.retrieval.chunk_store import STORE_FILENAME
from backend.retrieval.encoders import ModelNotCachedError
from backend.retrieval.retriever import DEFAULT_TOP_N, RetrievalFilters, RetrieverError
from backend.retrieval.vector_index import VectorIndexError
from backend.tracing import Tracer

logger = logging.getLogger(__name__)

TRACE_HEADER = "X-Trace-Id"
TRACE_ID = re.compile(r"[A-Za-z0-9-]{1,64}")
DEFAULT_CONDITION = "pcos"
MIN_QUESTION_CHARS = 5
MAX_QUESTION_CHARS = 500
MAX_TOP_N = 20
SERVICE_ERRORS = (VectorIndexError, LLMError, ModelNotCachedError, RetrieverError)
GRAPH_CHECKS = frozenset({"neo4j"})
GRAPH_UNAVAILABLE = "The graph pipeline is unavailable"


class Pipeline(Protocol):
    def warm_up(self) -> None: ...

    def close(self) -> None: ...

    def health(self, condition: str) -> list[HealthCheck]: ...

    def run(
        self,
        question: str,
        condition: str,
        top_n: int = DEFAULT_TOP_N,
        filters: RetrievalFilters | None = None,
        *,
        trace_id: str | None = None,
    ) -> QueryResponse: ...


class QueryRequest(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True, extra="forbid")

    question: str = Field(min_length=MIN_QUESTION_CHARS, max_length=MAX_QUESTION_CHARS)
    condition: str = DEFAULT_CONDITION
    top_n: int = Field(default=DEFAULT_TOP_N, ge=1, le=MAX_TOP_N)
    filters: RetrievalFilters | None = None


def available_conditions(settings: Settings) -> set[str]:
    """Conditions that are configured and have a built chunk store."""
    return {
        condition
        for condition in load_conditions()
        if (PROCESSED_DIR / condition / STORE_FILENAME).is_file()
    }


def _trace_id(request: Request) -> str:
    return getattr(request.state, "trace_id", "")


def create_app(
    *,
    settings_factory: Callable[[], Settings] = get_settings,
    pipeline_factory: Callable[[Settings], Pipeline] = build_vector_pipeline,
    graph_pipeline_factory: Callable[[Settings, Any], Pipeline] = build_graph_pipeline,
    agent_pipeline_factory: Callable[[Settings, Any, Any, str | None], Pipeline] = (
        build_agent_pipeline
    ),
    conditions_factory: Callable[[Settings], set[str]] = available_conditions,
    tracer_factory: Callable[[Settings], Tracer] = Tracer,
    results_dir: Path = RESULTS_DIR,
) -> FastAPI:
    """The graph and agent pipelines share the vector pipeline's models. If the graph pipeline
    cannot be set up, the app still serves the vector pipeline, the agent answers on the vector
    route, and the app reports itself degraded."""
    settings = settings_factory()
    tracer = tracer_factory(settings)

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        # Models are loaded once here, so no question pays for loading them.
        try:
            pipeline = pipeline_factory(settings)
            await run_in_threadpool(pipeline.warm_up)
        except (*SERVICE_ERRORS, ValueError) as error:
            logger.error("startup failed: %s", error)
            raise RuntimeError(f"startup failed: {error}") from None
        graph: Pipeline | None = None
        app.state.graph_error = None
        try:
            graph = graph_pipeline_factory(settings, pipeline)
            await run_in_threadpool(graph.warm_up)
        except (GraphUnavailableError, ValueError) as error:
            logger.warning("graph pipeline unavailable: %s", error)
            app.state.graph_error = str(error)
        try:
            agent = agent_pipeline_factory(settings, pipeline, graph, app.state.graph_error)
        except ValueError as error:
            logger.error("startup failed: %s", error)
            raise RuntimeError(f"startup failed: {error}") from None
        app.state.pipeline = pipeline
        app.state.graph_pipeline = graph
        app.state.agent_pipeline = agent
        app.state.conditions = conditions_factory(settings)
        try:
            yield
        finally:
            pipeline.close()
            if graph is not None:
                graph.close()

    app = FastAPI(title="Women's health research RAG", lifespan=lifespan)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origins,
        allow_methods=["GET", "POST"],
        allow_headers=["Content-Type", TRACE_HEADER],
        expose_headers=[TRACE_HEADER],
    )

    @app.middleware("http")
    async def trace(
        request: Request, call_next: Callable[[Request], Awaitable[Response]]
    ) -> Response:
        incoming = request.headers.get(TRACE_HEADER, "")
        trace_id = incoming if TRACE_ID.fullmatch(incoming) else uuid.uuid4().hex
        request.state.trace_id = trace_id
        try:
            response = await call_next(request)
        except Exception:
            # The stack trace goes to the server log only.
            logger.exception("unhandled error (trace %s)", trace_id)
            response = JSONResponse(
                status_code=500, content={"detail": "Internal error", "trace_id": trace_id}
            )
        response.headers[TRACE_HEADER] = trace_id
        return response

    @app.exception_handler(VectorIndexError)
    @app.exception_handler(LLMError)
    @app.exception_handler(ModelNotCachedError)
    @app.exception_handler(RetrieverError)
    @app.exception_handler(GraphUnavailableError)
    async def service_unavailable(request: Request, error: Exception) -> JSONResponse:
        trace_id = _trace_id(request)
        logger.warning("service unavailable (trace %s): %s", trace_id, error)
        return JSONResponse(
            status_code=503,
            content={"detail": f"A service is unavailable: {error}", "trace_id": trace_id},
        )

    def answer(
        name: str, pipeline: Pipeline, body: QueryRequest, request: Request
    ) -> QueryResponse:
        if body.condition not in request.app.state.conditions:
            known = ", ".join(sorted(request.app.state.conditions)) or "none"
            raise HTTPException(
                status_code=422, detail=f"unknown condition {body.condition!r}; known: {known}"
            )
        trace_id = _trace_id(request)
        with tracer.query(name, trace_id, body.question) as traced:
            response = pipeline.run(
                body.question,
                body.condition,
                top_n=body.top_n,
                filters=body.filters,
                trace_id=trace_id,
            )
            traced.finish(response)
        return response

    @app.post("/query/rag")
    def query_rag(body: QueryRequest, request: Request) -> QueryResponse:
        return answer("vector", request.app.state.pipeline, body, request)

    @app.post("/query/graphrag", response_model=None)
    def query_graphrag(body: QueryRequest, request: Request) -> QueryResponse | JSONResponse:
        graph: Pipeline | None = request.app.state.graph_pipeline
        if graph is None:
            detail = f"{GRAPH_UNAVAILABLE}: {request.app.state.graph_error}"
            return JSONResponse(
                status_code=503, content={"detail": detail, "trace_id": _trace_id(request)}
            )
        return answer("graph", graph, body, request)

    @app.post("/query/agent")
    def query_agent(body: QueryRequest, request: Request) -> QueryResponse:
        return answer("agent", request.app.state.agent_pipeline, body, request)

    @app.get("/evaluations")
    def evaluations() -> list[RunInfo]:
        return list_runs(results_dir)

    @app.get("/evaluations/{run}")
    def evaluation(run: str) -> EvaluationRun:
        try:
            return load_run(run, results_dir)
        except InvalidRunNameError as error:
            raise HTTPException(status_code=422, detail=str(error)) from None
        except RunNotFoundError as error:
            raise HTTPException(status_code=404, detail=str(error)) from None
        except RunUnreadableError as error:
            raise HTTPException(status_code=500, detail=str(error)) from None

    @app.get("/health")
    def health(request: Request, condition: str = DEFAULT_CONDITION) -> JSONResponse:
        """Unavailable when the vector pipeline cannot answer; degraded when only the graph
        pipeline cannot."""
        checks = request.app.state.pipeline.health(condition)
        graph: Pipeline | None = request.app.state.graph_pipeline
        if graph is None:
            detail = request.app.state.graph_error or GRAPH_UNAVAILABLE
            checks.append(HealthCheck(name="neo4j", ok=False, detail=detail))
        else:
            checks.extend(graph.health(condition))
        core_ok = all(check.ok for check in checks if check.name not in GRAPH_CHECKS)
        graph_ok = all(check.ok for check in checks if check.name in GRAPH_CHECKS)
        status = "unavailable" if not core_ok else "ok" if graph_ok else "degraded"
        body = HealthResponse(status=status, checks=checks)
        return JSONResponse(status_code=200 if core_ok else 503, content=body.model_dump())

    return app


app = create_app()
