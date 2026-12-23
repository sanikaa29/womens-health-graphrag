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
    graph_ms: float | None = None
    generation_ms: float
    total_ms: float
    retrieval: RetrievalTimings


class ModelNames(BaseModel):
    query_encoder: str
    reranker: str | None
    llm: str


Stance = Literal[1, 0, -1, "mixed"]


class FindingPaper(BaseModel):
    pmid: str
    study_type: str
    year: int | None
    stance: Stance
    quote: str | None


class FindingOut(BaseModel):
    """A finding as the graph grades it. Supporting papers share its direction; contradicting
    papers point the other way or find no effect against an effect, or an effect against no
    effect; mixed papers made claims both ways."""

    finding_id: str
    subject: str
    outcome: str
    comparator: str | None
    claim_type: str
    grade: str
    agreement: float
    direction: Literal[1, 0, -1] | None
    supporting: list[FindingPaper]
    contradicting: list[FindingPaper]
    mixed: list[FindingPaper]


class GraphNode(BaseModel):
    id: str
    kind: Literal["finding", "concept", "paper"]
    label: str


class GraphEdge(BaseModel):
    source: str
    target: str
    kind: Literal["subject", "outcome", "comparator", "stance", "supports", "contradicts"]
    stance: Stance | None = None


class Subgraph(BaseModel):
    nodes: list[GraphNode]
    edges: list[GraphEdge]


class TraceStep(BaseModel):
    node: str
    decision: str
    reason: str
    ms: float


class QueryResponse(BaseModel):
    trace_id: str
    pipeline: Literal["vector", "graph", "agent"]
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
    findings: list[FindingOut] | None = None
    graph: Subgraph | None = None
    route: Literal["vector", "graph", "abstain", "safety"] | None = None
    agent_trace: list[TraceStep] | None = None


class HealthCheck(BaseModel):
    name: str
    ok: bool
    detail: str


class HealthResponse(BaseModel):
    status: Literal["ok", "degraded", "unavailable"]
    checks: list[HealthCheck]
