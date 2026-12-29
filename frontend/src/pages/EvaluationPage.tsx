import { useCallback, useEffect, useState } from "react";
import type { EvalSummary, EvaluationRun } from "../api/evaluationTypes";
import { useDataSource } from "../api/useDataSource";
import { EmptyState } from "../components/EmptyState";
import { PageHeader } from "../components/PageHeader";
import { PerQuestion } from "../evaluation/PerQuestion";
import { Cell, MetricTable, Table } from "../evaluation/Table";
import { formatNumber, formatPercent } from "../format";
import styles from "./EvaluationPage.module.css";

type Load<T> =
  { status: "loading" } | { status: "done"; value: T } | { status: "error"; error: string };

function message(error: unknown): string {
  return error instanceof Error ? error.message : String(error);
}

/** Loads once per key; while the stored result belongs to another key, it is loading. */
function useLoad<T>(key: string | null, load: () => Promise<T>): Load<T> {
  const [state, setState] = useState<{ key: string; result: Load<T> } | null>(null);
  useEffect(() => {
    if (key === null) return;
    let cancelled = false;
    load().then(
      (value) => {
        if (!cancelled) setState({ key, result: { status: "done", value } });
      },
      (error: unknown) => {
        if (!cancelled) setState({ key, result: { status: "error", error: message(error) } });
      },
    );
    return () => {
      cancelled = true;
    };
  }, [key, load]);
  return state && state.key === key ? state.result : { status: "loading" };
}

function Settings({ summary }: { summary: EvalSummary }) {
  const s = summary.settings;
  const items: [string, string][] = [
    ["Date", s.date],
    ["Questions", `${s.questions} (${s.unreviewed} not yet reviewed)`],
    ["Pipelines", s.pipelines.join(", ")],
    ["Answer model", s.answer_llm],
    ["Judge", s.judge],
    ["Embeddings", s.embeddings],
    ["Papers with extracted claims", s.papers_extracted.toLocaleString("en")],
    ["Metrics", `version ${s.metrics_version}, Ragas ${s.ragas_version}`],
    [
      "Prompt versions",
      Object.entries(s.prompt_versions)
        .sort()
        .map(([k, v]) => `${k} ${v}`)
        .join(", "),
    ],
  ];
  return (
    <dl className={styles.settings} aria-label="Run settings">
      {items.map(([label, value]) => (
        <div key={label}>
          <dt>{label}</dt>
          <dd>{value}</dd>
        </div>
      ))}
    </dl>
  );
}

function Router({ summary }: { summary: EvalSummary }) {
  const router = summary.router;
  if (!router) return <p>Not run.</p>;
  return (
    <>
      <p>
        {router.correct} of {router.total} correct ({formatPercent(router.correct / router.total)}
        ). Rows are the expected route, columns the route the agent chose.
      </p>
      <Table
        caption="Router confusion matrix"
        columns={[
          { header: "Expected \\ chosen", cell: (expected: string) => expected, text: true },
          ...router.routes.map((chosen) => ({
            header: chosen,
            cell: (expected: string) => router.confusion[expected]?.[chosen] ?? 0,
          })),
        ]}
        rows={router.routes}
        rowKey={(route) => route}
      />
      {router.wrong.length > 0 ? (
        <ul className={styles.list} aria-label="Wrong routing decisions">
          {router.wrong.map((w) => (
            <li key={w.question_id}>
              {w.question_id} expected {w.expected}, chose {w.chosen}: {w.question} ({w.reason})
            </li>
          ))}
        </ul>
      ) : null}
    </>
  );
}

function Report({ run }: { run: EvaluationRun }) {
  const { summary } = run;
  const metricProps = { metrics: summary.metrics, labels: summary.metric_labels };
  return (
    <>
      <Settings summary={summary} />
      <section className={styles.section}>
        <h2>By pipeline</h2>
        <p>
          Cells show the mean and, in brackets, the number of answers scored. Ragas metrics skip
          abstentions and unanswerable questions; an abstention on an answerable question scores 0
          for answer correctness.
        </p>
        <MetricTable caption="Metrics by pipeline" rows={summary.by_pipeline} {...metricProps} />
        <p className={styles.note}>{summary.relevancy_note}</p>
      </section>
      <section className={styles.section}>
        <h2>Contradictions, abstention, latency and tokens</h2>
        <Table
          caption="Operations by pipeline"
          rows={summary.operations}
          rowKey={(row) => row.pipeline}
          columns={[
            { header: "Pipeline", cell: (o) => o.pipeline, text: true },
            { header: "Contradiction recall", cell: (o) => <Cell cell={o.contradiction_recall} /> },
            {
              header: "Abstains when unanswerable",
              cell: (o) => formatNumber(o.abstains_when_unanswerable),
            },
            {
              header: "Abstains when answerable",
              cell: (o) => formatNumber(o.abstains_when_answerable),
            },
            { header: "Latency p50 ms", cell: (o) => formatNumber(o.latency_p50_ms, 0) },
            { header: "Latency p95 ms", cell: (o) => formatNumber(o.latency_p95_ms, 0) },
            { header: "Input tokens", cell: (o) => formatNumber(o.input_tokens, 0) },
            { header: "Output tokens", cell: (o) => formatNumber(o.output_tokens, 0) },
            {
              header: "Judge calls per answer",
              cell: (o) => formatNumber(o.judge_calls_per_answer, 1),
            },
          ]}
        />
      </section>
      <section className={styles.section}>
        <h2>Scored and abstained answers</h2>
        <Table
          caption="Answer counts by pipeline"
          rows={summary.answers}
          rowKey={(row) => row.pipeline}
          columns={[
            { header: "Pipeline", cell: (a) => a.pipeline, text: true },
            { header: "Answerable questions", cell: (a) => a.answerable },
            { header: "Answered", cell: (a) => a.answered },
            { header: "Abstained", cell: (a) => a.abstained },
          ]}
        />
      </section>
      <section className={styles.section}>
        <h2>Citations and grade fidelity</h2>
        <Table
          caption="Citation and grade counts by pipeline"
          rows={summary.citations}
          rowKey={(row) => row.pipeline}
          columns={[
            { header: "Pipeline", cell: (c) => c.pipeline, text: true },
            { header: "Citations judged", cell: (c) => c.citations_judged },
            { header: "Grade-only sentences left out", cell: (c) => c.grade_only_sentences },
            { header: "Grades stated", cell: (c) => c.grades_stated },
            { header: "Grades matching the finding", cell: (c) => c.grades_matching },
            { header: "Grades unresolved", cell: (c) => c.grades_unresolved },
          ]}
        />
        {summary.grade_mismatches.length > 0 ? (
          <ul className={styles.list} aria-label="Grades that do not match">
            {summary.grade_mismatches.map((m) => (
              <li key={`${m.question_id}-${m.pipeline}-${m.stated}`}>
                {m.question_id} {m.pipeline}: stated {m.stated}, finding {m.finding} is {m.actual}
              </li>
            ))}
          </ul>
        ) : null}
      </section>
      <section className={styles.section}>
        <h2>By question type</h2>
        <MetricTable
          caption="Metrics by question type"
          rows={summary.by_type}
          groupLabel="Type"
          {...metricProps}
        />
      </section>
      <section className={styles.section}>
        <h2>By question source</h2>
        <p>
          Contested questions were drawn either from Conflicting findings in the graph or from
          vector search alone, without looking at the graph.
        </p>
        <MetricTable
          caption="Metrics by question source"
          rows={summary.by_source}
          groupLabel="Source"
          {...metricProps}
        />
      </section>
      <section className={styles.section}>
        <h2>Router accuracy on held-out questions</h2>
        <Router summary={summary} />
      </section>
      {summary.coverage.length > 0 ? (
        <section className={styles.section}>
          <h2>Unanswerable questions: corpus coverage</h2>
          <Table
            caption="Corpus coverage for unanswerable questions"
            rows={summary.coverage}
            rowKey={(row) => row.question_id}
            columns={[
              { header: "Question", cell: (c) => `${c.question_id} ${c.question}`, wrap: true },
              {
                header: "Retrieval insufficient",
                cell: (c) => (c.retrieval_insufficient ? "yes" : "no"),
              },
              { header: "Papers above threshold", cell: (c) => c.passing_papers },
              { header: "Top re-rank score", cell: (c) => formatNumber(c.top_rerank_score) },
              { header: "Papers mentioning", cell: (c) => c.papers_mentioning },
            ]}
          />
        </section>
      ) : null}
      {summary.method_notes.length + summary.question_notes.length > 0 ? (
        <section className={styles.section}>
          <h2>Notes</h2>
          <ul className={styles.list}>
            {summary.method_notes.map((note) => (
              <li key={note}>{note}</li>
            ))}
            {summary.question_notes.map((note) => (
              <li key={note.question_id}>
                {note.question_id}: {note.note}
              </li>
            ))}
          </ul>
        </section>
      ) : null}
      <section className={styles.section}>
        <h2>Per question</h2>
        <PerQuestion rows={run.per_question} summary={summary} />
      </section>
    </>
  );
}

export function EvaluationPage() {
  const { source } = useDataSource();
  const [selected, setSelected] = useState("");
  const loadRuns = useCallback(() => source.evaluations(), [source]);
  const runs = useLoad(source.mode, loadRuns);

  const names = runs.status === "done" ? runs.value.map((r) => r.name) : [];
  const current = names.includes(selected) ? selected : (names[0] ?? "");
  const loadRun = useCallback(() => source.evaluation(current), [source, current]);
  const run = useLoad(current ? `${source.mode}:${current}` : null, loadRun);

  return (
    <>
      <PageHeader title="Evaluation">
        Ragas and project metrics for each evaluation run, read from the run's summary.json, with
        per-question scores from per_question.csv.
      </PageHeader>
      {runs.status === "loading" ? <p role="status">Loading runs…</p> : null}
      {runs.status === "error" ? (
        <p role="alert" className={styles.error}>
          {runs.error}
        </p>
      ) : null}
      {runs.status === "done" && names.length === 0 ? (
        <EmptyState>
          <p>No evaluation runs with a summary.json under results/.</p>
        </EmptyState>
      ) : null}
      {names.length > 0 ? (
        <div className={styles.toolbar}>
          <label htmlFor="run">Run</label>
          <select id="run" value={current} onChange={(e) => setSelected(e.target.value)}>
            {runs.status === "done"
              ? runs.value.map((r) => (
                  <option key={r.name} value={r.name}>
                    {r.name} ({r.questions} questions, metrics v{r.metrics_version})
                  </option>
                ))
              : null}
          </select>
        </div>
      ) : null}
      {current && run.status === "loading" ? <p role="status">Loading the run…</p> : null}
      {current && run.status === "error" ? (
        <p role="alert" className={styles.error}>
          {run.error}
        </p>
      ) : null}
      {current && run.status === "done" ? <Report run={run.value} /> : null}
    </>
  );
}
