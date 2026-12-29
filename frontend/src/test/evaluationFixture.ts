import type { EvaluationRun, MetricRow, RunInfo } from "../api/evaluationTypes";

const METRICS = ["faithfulness", "answer_correctness"];

function row(
  pipeline: string,
  faithfulness: number | null,
  group: string | null = null,
): MetricRow {
  return {
    group,
    pipeline,
    metrics: {
      faithfulness: { mean: faithfulness, count: faithfulness === null ? 0 : 3 },
      answer_correctness: { mean: 0.5, count: 4 },
    },
  };
}

export function evaluationRun(name: string, date: string): EvaluationRun {
  return {
    name,
    summary: {
      settings: {
        date,
        pipelines: ["vector", "graph"],
        questions: 2,
        unreviewed: 1,
        answer_llm: "test-llm",
        judge: "test-judge",
        embeddings: "encoder@abc",
        prompt_versions: { answer: "v1", judge_citation: "v2" },
        retriever_models: { query_encoder: "encoder@abc", reranker: null },
        graph_fingerprint: null,
        papers_extracted: 1801,
        ragas_version: "0.4.4",
        metrics_version: "4",
      },
      metrics: METRICS,
      metric_labels: { faithfulness: "Faithfulness", answer_correctness: "Answer correctness" },
      by_pipeline: [row("vector", 0.87), row("graph", 0.91)],
      operations: [
        {
          pipeline: "vector",
          contradiction_recall: { mean: 0.5, count: 2 },
          abstains_when_unanswerable: 1,
          abstains_when_answerable: 0.25,
          latency_p50_ms: 12000,
          latency_p95_ms: 30000,
          input_tokens: 4000,
          output_tokens: 200,
          judge_calls_per_answer: 22.5,
        },
      ],
      answers: [{ pipeline: "vector", answerable: 4, answered: 3, abstained: 1 }],
      citations: [
        {
          pipeline: "graph",
          citations_judged: 9,
          grade_only_sentences: 1,
          grades_stated: 3,
          grades_matching: 2,
          grades_unresolved: 0,
        },
      ],
      grade_mismatches: [
        {
          question_id: "q02",
          pipeline: "graph",
          stated: "High",
          finding: "f1",
          actual: "Moderate",
        },
      ],
      by_type: [row("vector", null, "fact"), row("graph", 1, "fact")],
      by_source: [row("vector", 0.87, "graph")],
      contradiction_by_source: [],
      router: {
        correct: 9,
        total: 10,
        routes: ["vector", "graph"],
        confusion: { vector: { vector: 5, graph: 1 }, graph: { vector: 0, graph: 4 } },
        wrong: [
          {
            question_id: "r03",
            question: "Is drug C better?",
            expected: "vector",
            chosen: "graph",
            reason: "two concepts matched",
          },
        ],
      },
      coverage: [],
      relevancy_note: "Relevancy note.",
      method_notes: ["A method note."],
      question_notes: [],
      judge_samples: 20,
    },
    per_question: [
      {
        question_id: "q01",
        type: "fact",
        pipeline: "vector",
        route: "",
        status: "abstained",
        faithfulness: "",
        answer_correctness: "0.0",
        latency_ms: "35082",
      },
      {
        question_id: "q01",
        type: "fact",
        pipeline: "graph",
        route: "graph",
        status: "scored",
        faithfulness: "1.0",
        answer_correctness: "0.5471",
        latency_ms: "19181",
      },
      {
        question_id: "q02",
        type: "comparison",
        pipeline: "graph",
        route: "graph",
        status: "scored",
        faithfulness: "0.75",
        answer_correctness: "0.48",
        latency_ms: "900",
      },
    ],
  };
}

export const RUNS: RunInfo[] = [
  {
    name: "eval_2026-12-28",
    date: "2026-12-28",
    questions: 40,
    pipelines: [],
    metrics_version: "4",
  },
  {
    name: "pilot_2026-12-24",
    date: "2026-12-24",
    questions: 5,
    pipelines: [],
    metrics_version: "2",
  },
];
