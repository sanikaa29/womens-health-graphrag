import logging
import re
import uuid
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
from typing import Protocol

from fastapi import FastAPI, HTTPException, Request, Response
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field
from starlette.concurrency import run_in_threadpool

from backend.config import PROCESSED_DIR, Settings, get_settings, load_conditions
from backend.llm import LLMError
from backend.pipelines.schemas import HealthCheck, HealthResponse, QueryResponse
from backend.pipelines.vector_rag import build_vector_pipeline
from backend.retrieval.chunk_store import STORE_FILENAME
from backend.retrieval.encoders import ModelNotCachedError
from backend.retrieval.retriever import DEFAULT_TOP_N, RetrievalFilters, RetrieverError
from backend.retrieval.vector_index import VectorIndexError

logger = logging.getLogger(__name__)

TRACE_HEADER = "X-Trace-Id"
TRACE_ID = re.compile(r"[A-Za-z0-9-]{1,64}")
DEFAULT_CONDITION = "pcos"
MIN_QUESTION_CHARS = 5
MAX_QUESTION_CHARS = 500
MAX_TOP_N = 20
SERVICE_ERRORS = (VectorIndexError, LLMError, ModelNotCachedError, RetrieverError)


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
    conditions_factory: Callable[[Settings], set[str]] = available_conditions,
) -> FastAPI:
    settings = settings_factory()

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        # Models are loaded once here, so no question pays for loading them.
        try:
            pipeline = pipeline_factory(settings)
            await run_in_threadpool(pipeline.warm_up)
        except (*SERVICE_ERRORS, ValueError) as error:
            logger.error("startup failed: %s", error)
            raise RuntimeError(f"startup failed: {error}") from None
        app.state.pipeline = pipeline
        app.state.conditions = conditions_factory(settings)
        try:
            yield
        finally:
            pipeline.close()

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
    async def service_unavailable(request: Request, error: Exception) -> JSONResponse:
        trace_id = _trace_id(request)
        logger.warning("service unavailable (trace %s): %s", trace_id, error)
        return JSONResponse(
            status_code=503,
            content={"detail": f"A service is unavailable: {error}", "trace_id": trace_id},
        )

    @app.post("/query/rag")
    def query_rag(body: QueryRequest, request: Request) -> QueryResponse:
        if body.condition not in request.app.state.conditions:
            known = ", ".join(sorted(request.app.state.conditions)) or "none"
            raise HTTPException(
                status_code=422, detail=f"unknown condition {body.condition!r}; known: {known}"
            )
        pipeline: Pipeline = request.app.state.pipeline
        return pipeline.run(
            body.question,
            body.condition,
            top_n=body.top_n,
            filters=body.filters,
            trace_id=_trace_id(request),
        )

    @app.get("/health")
    def health(request: Request, condition: str = DEFAULT_CONDITION) -> JSONResponse:
        checks = request.app.state.pipeline.health(condition)
        ok = all(check.ok for check in checks)
        body = HealthResponse(status="ok" if ok else "unavailable", checks=checks)
        return JSONResponse(status_code=200 if ok else 503, content=body.model_dump())

    return app


app = create_app()
