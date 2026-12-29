import type { Finding, PipelineName, QueryResponse } from "../api/types";

export const QUESTION = "Does drug A improve ovulation compared with drug B in PCOS?";

const timings = {
  retrieval_ms: 1200,
  graph_ms: null,
  generation_ms: 800,
  total_ms: 2100,
  retrieval: {
    encode_ms: 50,
    vector_search_ms: 300,
    chunk_lookup_ms: 10,
    rerank_ms: 840,
    total_ms: 1200,
  },
};

function base(pipeline: PipelineName, answer: string): QueryResponse {
  return {
    trace_id: `trace-${pipeline}`,
    pipeline,
    question: QUESTION,
    condition: "pcos",
    answer,
    citations: [
      {
        pmid: "10000001",
        title: "Drug A versus drug B: a meta-analysis",
        year: 2024,
        study_type: "Meta-Analysis",
        journal: "Journal of Examples",
        url: "https://pubmed.ncbi.nlm.nih.gov/10000001/",
      },
    ],
    sources: [],
    insufficient_evidence: false,
    warnings: [],
    disclaimer: "Research summary, not medical advice.",
    timings,
    usage: { input_tokens: 1000, output_tokens: 100, cost_usd: 0 },
    finish_reason: "STOP",
    prompt_version: "v1",
    models: { query_encoder: "encoder@abc", reranker: "reranker@def", llm: "test-llm" },
  };
}

export const FINDING: Finding = {
  finding_id: "pcos:tx:a>ovulation|vs:b",
  subject: "Drug A",
  outcome: "Ovulation rate",
  comparator: "Drug B",
  claim_type: "treatment_effect",
  grade: "Conflicting",
  agreement: 0.6,
  direction: 1,
  supporting: [
    {
      pmid: "10000001",
      study_type: "Meta-Analysis",
      year: 2024,
      stance: 1,
      quote: "Drug A raised the ovulation rate.",
    },
  ],
  contradicting: [
    {
      pmid: "10000002",
      study_type: "Randomized Controlled Trial",
      year: 2022,
      stance: 0,
      quote: "No difference in ovulation.",
    },
  ],
  mixed: [
    { pmid: "10000003", study_type: "Cohort Study", year: 2020, stance: "mixed", quote: null },
  ],
};

const graph = {
  nodes: [
    {
      id: FINDING.finding_id,
      kind: "finding" as const,
      label: "Drug A -> Ovulation rate vs Drug B",
    },
    { id: "c:a", kind: "concept" as const, label: "Drug A" },
    { id: "c:ov", kind: "concept" as const, label: "Ovulation rate" },
    { id: "pmid:10000001", kind: "paper" as const, label: "PMID 10000001" },
    { id: "pmid:10000002", kind: "paper" as const, label: "PMID 10000002" },
    { id: "pmid:10000003", kind: "paper" as const, label: "PMID 10000003" },
  ],
  edges: [
    { source: FINDING.finding_id, target: "c:a", kind: "subject" as const, stance: null },
    { source: FINDING.finding_id, target: "c:ov", kind: "outcome" as const, stance: null },
    {
      source: "pmid:10000001",
      target: FINDING.finding_id,
      kind: "stance" as const,
      stance: 1 as const,
    },
    {
      source: "pmid:10000002",
      target: FINDING.finding_id,
      kind: "stance" as const,
      stance: 0 as const,
    },
    {
      source: "pmid:10000003",
      target: FINDING.finding_id,
      kind: "stance" as const,
      stance: "mixed" as const,
    },
  ],
};

export const VECTOR: QueryResponse = base("vector", "Drug A raised ovulation [PMID:10000001].");

export const GRAPH: QueryResponse = {
  ...base("graph", "The graph grades this Conflicting [PMID:10000001] [PMID:10000002]."),
  timings: { ...timings, graph_ms: 95 },
  warnings: ["One cited paper is a single trial."],
  findings: [FINDING],
  graph,
};

export const AGENT: QueryResponse = {
  ...GRAPH,
  pipeline: "agent",
  trace_id: "trace-agent",
  route: "graph",
  agent_trace: [
    { node: "safety", decision: "pass", reason: "no personal medical request", ms: 0.1 },
    { node: "classify", decision: "comparison", reason: 'matched "compared with"', ms: 0.2 },
    { node: "plan", decision: "1 query", reason: "the question as asked", ms: 0 },
    { node: "retrieve", decision: "sufficient", reason: "8 papers above threshold", ms: 1200 },
    { node: "graph_lookup", decision: "1 finding", reason: "concepts: Drug A, Drug B", ms: 95 },
    { node: "route", decision: "graph", reason: "head-to-head comparison in the graph", ms: 0.1 },
    { node: "synthesize", decision: "answered", reason: "graph answer with 2 citations", ms: 800 },
  ],
};

export const RESPONSES: Record<PipelineName, QueryResponse> = {
  vector: VECTOR,
  graph: GRAPH,
  agent: AGENT,
};
