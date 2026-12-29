import { useMemo, useState } from "react";
import type { EvalSummary } from "../api/evaluationTypes";
import { formatMs, formatNumber } from "../format";
import { Table, type Column } from "./Table";
import styles from "../pages/EvaluationPage.module.css";

type Row = Record<string, string>;

function numberCell(value: string | undefined): string {
  if (value === undefined || value === "") return "-";
  const parsed = Number(value);
  return Number.isNaN(parsed) ? value : formatNumber(parsed);
}

function unique(rows: Row[], key: string): string[] {
  return [...new Set(rows.map((row) => row[key] ?? ""))].filter(Boolean);
}

export function PerQuestion({ rows, summary }: { rows: Row[]; summary: EvalSummary }) {
  const [pipeline, setPipeline] = useState("");
  const [type, setType] = useState("");
  const shown = useMemo(
    () =>
      rows.filter(
        (row) => (!pipeline || row.pipeline === pipeline) && (!type || row.type === type),
      ),
    [rows, pipeline, type],
  );
  const columns: Column<Row>[] = [
    { header: "Question", cell: (row) => row.question_id, text: true },
    { header: "Type", cell: (row) => row.type, text: true },
    { header: "Pipeline", cell: (row) => row.pipeline, text: true },
    { header: "Route", cell: (row) => row.route || "-", text: true },
    { header: "Status", cell: (row) => row.status, text: true },
    ...summary.metrics.map((metric) => ({
      header: summary.metric_labels[metric] ?? metric,
      cell: (row: Row) => numberCell(row[metric]),
    })),
    { header: "Latency", cell: (row) => formatMs(row.latency_ms ? Number(row.latency_ms) : null) },
  ];
  if (rows.length === 0) return <p className={styles.muted}>No per-question rows in this run.</p>;
  return (
    <>
      <div className={styles.filters}>
        <label>
          Pipeline{" "}
          <select value={pipeline} onChange={(e) => setPipeline(e.target.value)}>
            <option value="">All</option>
            {unique(rows, "pipeline").map((name) => (
              <option key={name}>{name}</option>
            ))}
          </select>
        </label>
        <label>
          Question type{" "}
          <select value={type} onChange={(e) => setType(e.target.value)}>
            <option value="">All</option>
            {unique(rows, "type").map((name) => (
              <option key={name}>{name}</option>
            ))}
          </select>
        </label>
        <span className={styles.muted}>
          {shown.length} of {rows.length} answers
        </span>
      </div>
      <Table
        caption="Scores per question and pipeline"
        columns={columns}
        rows={shown}
        rowKey={(row) => `${row.question_id}-${row.pipeline}`}
      />
    </>
  );
}
