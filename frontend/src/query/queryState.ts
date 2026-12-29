import { createContext } from "react";
import type { PipelineName, QueryResponse } from "../api/types";

export type PipelineResult =
  | { status: "idle" }
  | { status: "loading" }
  | { status: "done"; response: QueryResponse }
  | { status: "error"; error: string };

export interface QueryState {
  question: string;
  results: Record<PipelineName, PipelineResult>;
  ask(question: string): void;
}

export const IDLE: Record<PipelineName, PipelineResult> = {
  vector: { status: "idle" },
  graph: { status: "idle" },
  agent: { status: "idle" },
};

export const QueryContext = createContext<QueryState | null>(null);
