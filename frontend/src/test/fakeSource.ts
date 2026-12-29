import type { DataSource, Mode } from "../api/source";
import type { HealthResponse, PipelineName, QueryResponse } from "../api/types";

export function fakeSource(
  mode: Mode,
  overrides: Partial<Omit<DataSource, "mode">> = {},
): DataSource {
  const health: HealthResponse = { status: "ok", checks: [] };
  return {
    mode,
    health: async () => health,
    query: async (pipeline: PipelineName): Promise<QueryResponse> => {
      throw new Error(`no ${pipeline} answer`);
    },
    sampleQuestions: async () => [],
    evaluations: async () => [],
    evaluation: async (name: string) => {
      throw new Error(`no run ${name}`);
    },
    ...overrides,
  };
}
