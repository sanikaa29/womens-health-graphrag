from typing import Literal

from pydantic import BaseModel

from backend.retrieval.retriever import RetrievalTimings, RetrievedChunk

DISCLAIMER = "Research summary, not medical advice."
PUBMED_URL = "https://pubmed.ncbi.nlm.nih.gov/{pmid}/"


class Citation(BaseModel):
    pmid: str
    title: str
    year: int | None
    study_type: str
    journal: str | None
    url: str


class Usage(BaseModel):
    input_tokens: int = 0
    output_tokens: int = 0
    cost_usd: float = 0.0


class PipelineTimings(BaseModel):
    retrieval_ms: float
    generation_ms: float
    total_ms: float
    retrieval: RetrievalTimings


class ModelNames(BaseModel):
    query_encoder: str
    reranker: str | None
    llm: str


class QueryResponse(BaseModel):
    trace_id: str
    pipeline: Literal["vector"]
    question: str
    condition: str
    answer: str
    citations: list[Citation]
    sources: list[RetrievedChunk]
    insufficient_evidence: bool
    warnings: list[str]
    disclaimer: str = DISCLAIMER
    timings: PipelineTimings
    usage: Usage
    finish_reason: str | None
    prompt_version: str
    models: ModelNames


class HealthCheck(BaseModel):
    name: str
    ok: bool
    detail: str


class HealthResponse(BaseModel):
    status: Literal["ok", "unavailable"]
    checks: list[HealthCheck]
