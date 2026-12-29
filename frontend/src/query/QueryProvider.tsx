import { useCallback, useMemo, useRef, useState, type ReactNode } from "react";
import { PIPELINES } from "../api/source";
import type { PipelineName } from "../api/types";
import { useDataSource } from "../api/useDataSource";
import { IDLE, QueryContext, type PipelineResult } from "./queryState";

/** Keeps the last question's answers, so the trace and graph pages can show them. */
export function QueryProvider({ children }: { children: ReactNode }) {
  const { source } = useDataSource();
  const [question, setQuestion] = useState("");
  const [results, setResults] = useState<Record<PipelineName, PipelineResult>>(IDLE);
  const latest = useRef(0);

  const ask = useCallback(
    (text: string) => {
      const run = ++latest.current;
      setQuestion(text);
      setResults({
        vector: { status: "loading" },
        graph: { status: "loading" },
        agent: { status: "loading" },
      });
      for (const pipeline of PIPELINES) {
        source
          .query(pipeline, text)
          .then(
            (response): PipelineResult => ({ status: "done", response }),
            (error: unknown): PipelineResult => ({
              status: "error",
              error: error instanceof Error ? error.message : String(error),
            }),
          )
          .then((result) => {
            if (run === latest.current) {
              setResults((current) => ({ ...current, [pipeline]: result }));
            }
          });
      }
    },
    [source],
  );

  const value = useMemo(() => ({ question, results, ask }), [question, results, ask]);
  return <QueryContext.Provider value={value}>{children}</QueryContext.Provider>;
}
