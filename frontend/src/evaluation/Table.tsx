import type { ReactNode } from "react";
import type { MetricCell, MetricRow } from "../api/evaluationTypes";
import { formatNumber } from "../format";
import styles from "./Table.module.css";

export interface Column<T> {
  header: string;
  cell(row: T): ReactNode;
  text?: boolean;
  wrap?: boolean;
}

interface Props<T> {
  caption: string;
  columns: Column<T>[];
  rows: T[];
  rowKey(row: T, index: number): string;
}

export function Table<T>({ caption, columns, rows, rowKey }: Props<T>) {
  return (
    <div className={styles.wrap}>
      <table className={styles.table}>
        <caption className="visually-hidden">{caption}</caption>
        <thead>
          <tr>
            {columns.map((column) => (
              <th key={column.header} scope="col">
                {column.header}
              </th>
            ))}
          </tr>
        </thead>
        <tbody>
          {rows.map((row, index) => (
            <tr key={rowKey(row, index)}>
              {columns.map((column) => (
                <td
                  key={column.header}
                  className={column.wrap ? styles.wrapText : column.text ? styles.text : undefined}
                >
                  {column.cell(row)}
                </td>
              ))}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

export function Cell({ cell }: { cell: MetricCell | undefined }) {
  if (!cell) return <>-</>;
  return (
    <>
      {formatNumber(cell.mean)}
      <span className={styles.count} aria-label={`over ${cell.count} answers`}>
        ({cell.count})
      </span>
    </>
  );
}

export function MetricTable({
  caption,
  rows,
  metrics,
  labels,
  groupLabel,
}: {
  caption: string;
  rows: MetricRow[];
  metrics: string[];
  labels: Record<string, string>;
  groupLabel?: string;
}) {
  const columns: Column<MetricRow>[] = [
    ...(groupLabel
      ? [{ header: groupLabel, cell: (row: MetricRow) => row.group ?? "", text: true }]
      : []),
    { header: "Pipeline", cell: (row) => row.pipeline, text: true },
    ...metrics.map((metric) => ({
      header: labels[metric] ?? metric,
      cell: (row: MetricRow) => <Cell cell={row.metrics[metric]} />,
    })),
  ];
  return (
    <Table
      caption={caption}
      columns={columns}
      rows={rows}
      rowKey={(row) => `${row.group ?? ""}-${row.pipeline}`}
    />
  );
}
