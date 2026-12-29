export interface MetricCell {
  mean: number | null;
  count: number;
}

export interface MetricRow {
  group: string | null;
  pipeline: string;
  metrics: Record<string, MetricCell>;
}

export interface RunSettings {
  date: string;
  pipelines: string[];
  questions: number;
  unreviewed: number;
  answer_llm: string;
  judge: string;
  embeddings: string;
  prompt_versions: Record<string, string>;
  retriever_models: Record<string, string | null>;
  graph_fingerprint: string | null;
  papers_extracted: number;
  ragas_version: string;
  metrics_version: string;
}

export interface OperationsRow {
  pipeline: string;
  contradiction_recall: MetricCell;
  abstains_when_unanswerable: number | null;
  abstains_when_answerable: number | null;
  latency_p50_ms: number | null;
  latency_p95_ms: number | null;
  input_tokens: number | null;
  output_tokens: number | null;
  judge_calls_per_answer: number | null;
}

export interface AnswerCounts {
  pipeline: string;
  answerable: number;
  answered: number;
  abstained: number;
}

export interface CitationCounts {
  pipeline: string;
  citations_judged: number;
  grade_only_sentences: number;
  grades_stated: number;
  grades_matching: number;
  grades_unresolved: number;
}

export interface GradeMismatch {
  question_id: string;
  pipeline: string;
  stated: string;
  finding: string | null;
  actual: string | null;
}

export interface SourceRecall {
  source: string;
  pipeline: string;
  contradiction_recall: MetricCell;
}

export interface RouterSummary {
  correct: number;
  total: number;
  routes: string[];
  confusion: Record<string, Record<string, number>>;
  wrong: {
    question_id: string;
    question: string;
    expected: string;
    chosen: string;
    reason: string;
  }[];
}

export interface CoverageEvidence {
  question_id: string;
  question: string;
  retrieval_insufficient: boolean;
  passing_papers: number;
  top_rerank_score: number | null;
  min_score: number;
  terms: string[];
  papers_mentioning: number;
}

export interface EvalSummary {
  settings: RunSettings;
  metrics: string[];
  metric_labels: Record<string, string>;
  by_pipeline: MetricRow[];
  operations: OperationsRow[];
  answers: AnswerCounts[];
  citations: CitationCounts[];
  grade_mismatches: GradeMismatch[];
  by_type: MetricRow[];
  by_source: MetricRow[];
  contradiction_by_source: SourceRecall[];
  router: RouterSummary | null;
  coverage: CoverageEvidence[];
  relevancy_note: string;
  method_notes: string[];
  question_notes: { question_id: string; question: string; note: string }[];
  judge_samples: number;
}

export interface RunInfo {
  name: string;
  date: string;
  questions: number;
  pipelines: string[];
  metrics_version: string;
}

export interface EvaluationRun {
  name: string;
  summary: EvalSummary;
  /** Rows of per_question.csv, every value as text. */
  per_question: Record<string, string>[];
}
