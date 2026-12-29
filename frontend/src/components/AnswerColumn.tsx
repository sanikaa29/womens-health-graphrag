import type { PipelineName, QueryResponse } from "../api/types";
import { formatMs, PIPELINE_LABELS, ROUTE_LABELS } from "../format";
import type { PipelineResult } from "../query/queryState";
import { AnswerText, PubMedLink } from "./AnswerText";
import { Badge } from "./Badge";
import { FindingCard } from "./FindingCard";
import styles from "./AnswerColumn.module.css";

function Timings({ response }: { response: QueryResponse }) {
  const { timings } = response;
  const rows: [string, number | null][] = [
    ["Total", timings.total_ms],
    ["Retrieval", timings.retrieval_ms],
    ["Re-rank", timings.retrieval.rerank_ms],
    ["Graph", timings.graph_ms],
    ["Generation", timings.generation_ms],
  ];
  return (
    <dl className={styles.timings}>
      {rows
        .filter(([, ms]) => ms !== null)
        .map(([label, ms]) => (
          <div key={label}>
            <dt>{label}</dt>
            <dd>{formatMs(ms)}</dd>
          </div>
        ))}
    </dl>
  );
}

function Answer({ response }: { response: QueryResponse }) {
  const findings = response.findings ?? [];
  return (
    <>
      {response.warnings.length > 0 ? (
        <ul className={styles.warnings} aria-label="Warnings">
          {response.warnings.map((warning) => (
            <li key={warning}>{warning}</li>
          ))}
        </ul>
      ) : null}
      <section className={styles.section} aria-label="Answer">
        <AnswerText answer={response.answer} />
      </section>
      {response.citations.length > 0 ? (
        <section className={styles.section}>
          <h3>Citations ({response.citations.length})</h3>
          <ol className={styles.citations}>
            {response.citations.map((citation) => (
              <li key={citation.pmid}>
                {citation.title} <PubMedLink pmid={citation.pmid} />
                <span className={styles.citationMeta}>
                  {citation.study_type}
                  {citation.year ? `, ${citation.year}` : ""}
                  {citation.journal ? `, ${citation.journal}` : ""}
                </span>
              </li>
            ))}
          </ol>
        </section>
      ) : null}
      {findings.length > 0 ? (
        <section className={styles.section}>
          <h3>Findings ({findings.length})</h3>
          <div className={styles.findings}>
            {findings.map((finding) => (
              <FindingCard key={finding.finding_id} finding={finding} />
            ))}
          </div>
        </section>
      ) : null}
      <section className={styles.section}>
        <h3>Timings</h3>
        <Timings response={response} />
      </section>
      <p className={styles.disclaimer}>
        {response.models.llm}, prompt {response.prompt_version}. {response.disclaimer}
      </p>
    </>
  );
}

export function AnswerColumn({
  pipeline,
  result,
}: {
  pipeline: PipelineName;
  result: PipelineResult;
}) {
  const response = result.status === "done" ? result.response : null;
  return (
    <section className={styles.column} aria-labelledby={`column-${pipeline}`}>
      <div className={styles.head}>
        <h2 id={`column-${pipeline}`}>{PIPELINE_LABELS[pipeline]}</h2>
        {response ? (
          <div className={styles.badges}>
            {response.route ? <Badge tone="accent">{ROUTE_LABELS[response.route]}</Badge> : null}
            {response.insufficient_evidence ? (
              <Badge tone="low">Insufficient evidence</Badge>
            ) : null}
            <Badge>{response.citations.length} cited</Badge>
          </div>
        ) : null}
      </div>
      {result.status === "idle" ? <p className={styles.status}>No question asked yet.</p> : null}
      {result.status === "loading" ? (
        <p className={styles.status} role="status">
          Answering…
        </p>
      ) : null}
      {result.status === "error" ? (
        <p className={styles.error} role="alert">
          {result.error}
        </p>
      ) : null}
      {response ? <Answer response={response} /> : null}
    </section>
  );
}
