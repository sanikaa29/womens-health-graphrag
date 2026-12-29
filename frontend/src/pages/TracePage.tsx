import type { QueryResponse } from "../api/types";
import { Badge } from "../components/Badge";
import { EmptyState } from "../components/EmptyState";
import { PageHeader } from "../components/PageHeader";
import { QuestionResult } from "../components/QuestionResult";
import { formatMs, formatPercent, ROUTE_LABELS, stepLabel } from "../format";
import styles from "./TracePage.module.css";

function Timeline({ response }: { response: QueryResponse }) {
  const steps = response.agent_trace ?? [];
  if (steps.length === 0) {
    return (
      <EmptyState>
        <p>This answer has no agent trace.</p>
      </EmptyState>
    );
  }
  const total = steps.reduce((sum, step) => sum + step.ms, 0);
  return (
    <>
      <div className={styles.summary}>
        <span className={styles.question}>{response.question}</span>
        {response.route ? <Badge tone="accent">{ROUTE_LABELS[response.route]}</Badge> : null}
        <span className={styles.total}>
          {steps.length} steps, {formatMs(total)} in the steps,{" "}
          {formatMs(response.timings.total_ms)} in all
        </span>
      </div>
      <ol className={styles.timeline} aria-label="Agent steps">
        {steps.map((step, index) => {
          const share = total > 0 ? step.ms / total : 0;
          return (
            <li key={`${step.node}-${index}`} className={styles.step}>
              <span className={styles.index} aria-hidden="true">
                {index + 1}
              </span>
              <div className={styles.card}>
                <div className={styles.head}>
                  <h2 className={styles.node}>{stepLabel(step.node)}</h2>
                  <span className={styles.ms}>
                    {formatMs(step.ms)} ({formatPercent(share)})
                  </span>
                </div>
                <p className={styles.decision}>
                  Decision: <strong>{step.decision}</strong>
                </p>
                <p className={styles.reason}>{step.reason}</p>
                <div
                  className={styles.bar}
                  role="img"
                  aria-label={`${formatPercent(share)} of the agent's time`}
                >
                  <div className={styles.fill} style={{ width: `${share * 100}%` }} />
                </div>
              </div>
            </li>
          );
        })}
      </ol>
    </>
  );
}

export function TracePage() {
  return (
    <>
      <PageHeader title="Agent trace">
        The agent's steps for the last question: what each step decided, why, and how long it took.
      </PageHeader>
      <QuestionResult pipeline="agent">
        {(response) => <Timeline response={response} />}
      </QuestionResult>
    </>
  );
}
