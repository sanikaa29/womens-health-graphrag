export type PipelineName = "vector" | "graph" | "agent";
export type Route = "vector" | "graph" | "abstain" | "safety";
export type Stance = 1 | 0 | -1 | "mixed";
export type Grade = "High" | "Moderate" | "Low" | "Conflicting" | (string & {});

export interface Citation {
  pmid: string;
  title: string;
  year: number | null;
  study_type: string;
  journal: string | null;
  url: string;
}

export interface RetrievedChunk {
  chunk_id: string;
  pmid: string;
  title: string;
  year: number | null;
  journal: string | null;
  study_type: string;
  evidence_weight: number;
  section: string;
  text: string;
  vector_score: number;
  rerank_score: number | null;
  rank: number;
  low_relevance: boolean;
}

export interface RetrievalTimings {
  encode_ms: number;
  vector_search_ms: number;
  chunk_lookup_ms: number;
  rerank_ms: number;
  total_ms: number;
}

export interface PipelineTimings {
  retrieval_ms: number;
  graph_ms: number | null;
  generation_ms: number;
  total_ms: number;
  retrieval: RetrievalTimings;
}

export interface FindingPaper {
  pmid: string;
  study_type: string;
  year: number | null;
  stance: Stance;
  quote: string | null;
}

export interface Finding {
  finding_id: string;
  subject: string;
  outcome: string;
  comparator: string | null;
  claim_type: string;
  grade: Grade;
  agreement: number;
  direction: 1 | 0 | -1 | null;
  supporting: FindingPaper[];
  contradicting: FindingPaper[];
  mixed: FindingPaper[];
}

export type NodeKind = "finding" | "concept" | "paper";
export type EdgeKind = "subject" | "outcome" | "comparator" | "stance" | "supports" | "contradicts";

export interface GraphNode {
  id: string;
  kind: NodeKind;
  label: string;
}

export interface GraphEdge {
  source: string;
  target: string;
  kind: EdgeKind;
  stance: Stance | null;
}

export interface Subgraph {
  nodes: GraphNode[];
  edges: GraphEdge[];
}

export interface TraceStep {
  node: string;
  decision: string;
  reason: string;
  ms: number;
}

export interface QueryResponse {
  trace_id: string;
  pipeline: PipelineName;
  question: string;
  condition: string;
  answer: string;
  citations: Citation[];
  sources: RetrievedChunk[];
  insufficient_evidence: boolean;
  warnings: string[];
  disclaimer: string;
  timings: PipelineTimings;
  usage: { input_tokens: number; output_tokens: number; cost_usd: number };
  finish_reason: string | null;
  prompt_version: string;
  models: { query_encoder: string; reranker: string | null; llm: string };
  findings?: Finding[] | null;
  graph?: Subgraph | null;
  route?: Route | null;
  agent_trace?: TraceStep[] | null;
}

export interface HealthCheck {
  name: string;
  ok: boolean;
  detail: string;
}

export interface HealthResponse {
  status: "ok" | "degraded" | "unavailable";
  checks: HealthCheck[];
}
