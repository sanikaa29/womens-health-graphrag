import { Link } from "react-router-dom";
import type { PipelineName, QueryResponse } from "../api/types";
import { PIPELINE_LABELS } from "../format";
import { useQueryState } from "../query/useQueryState";
import { EmptyState } from "./EmptyState";

interface Props {
  pipeline: PipelineName;
  children(response: QueryResponse): React.ReactNode;
}

/** Renders one pipeline's answer to the last question, or says why there is none. */
export function QuestionResult({ pipeline, children }: Props) {
  const { results } = useQueryState();
  const result = results[pipeline];
  const label = PIPELINE_LABELS[pipeline];
  if (result.status === "idle") {
    return (
      <EmptyState>
        <p>
          No question asked yet. <Link to="/">Ask one on the query page</Link>, then come back.
        </p>
      </EmptyState>
    );
  }
  if (result.status === "loading") {
    return (
      <EmptyState>
        <p role="status">Waiting for the {label} answer…</p>
      </EmptyState>
    );
  }
  if (result.status === "error") {
    return (
      <EmptyState>
        <p role="alert">
          The {label} pipeline failed: {result.error}
        </p>
      </EmptyState>
    );
  }
  return <>{children(result.response)}</>;
}
