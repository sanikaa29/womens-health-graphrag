import type { EvaluationRun, RunInfo } from "./evaluationTypes";
import type { HealthResponse, PipelineName, QueryResponse } from "./types";

export const PIPELINES: readonly PipelineName[] = ["vector", "graph", "agent"];

export const ENDPOINTS: Record<PipelineName, string> = {
  vector: "/query/rag",
  graph: "/query/graphrag",
  agent: "/query/agent",
};

export type Mode = "live" | "sample";

export class ApiError extends Error {
  readonly status: number;

  constructor(status: number, message: string) {
    super(message);
    this.name = "ApiError";
    this.status = status;
  }
}

/** Where the pages get their data: the FastAPI backend, or the cached sample files. */
export interface DataSource {
  readonly mode: Mode;
  health(): Promise<HealthResponse>;
  query(pipeline: PipelineName, question: string): Promise<QueryResponse>;
  sampleQuestions(): Promise<string[]>;
  evaluations(): Promise<RunInfo[]>;
  evaluation(name: string): Promise<EvaluationRun>;
}

export type Fetch = typeof fetch;

async function readJson<T>(response: Response): Promise<T> {
  if (response.ok) return (await response.json()) as T;
  let detail = response.statusText;
  try {
    const body = (await response.json()) as { detail?: unknown };
    if (typeof body.detail === "string") detail = body.detail;
    else if (body.detail !== undefined) detail = JSON.stringify(body.detail);
  } catch {
    // The body was not JSON; the status text is all there is.
  }
  return Promise.reject(new ApiError(response.status, detail || `HTTP ${response.status}`));
}

export function liveSource(fetcher: Fetch = fetch, base = "/api"): DataSource {
  return {
    mode: "live",
    async health() {
      return readJson<HealthResponse>(await fetcher(`${base}/health`));
    },
    async query(pipeline, question) {
      const response = await fetcher(`${base}${ENDPOINTS[pipeline]}`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ question }),
      });
      return readJson<QueryResponse>(response);
    },
    async sampleQuestions() {
      return sampleSource(fetcher)
        .sampleQuestions()
        .catch(() => []);
    },
    async evaluations() {
      return readJson<RunInfo[]>(await fetcher(`${base}/evaluations`));
    },
    async evaluation(name) {
      return readJson<EvaluationRun>(
        await fetcher(`${base}/evaluations/${encodeURIComponent(name)}`),
      );
    },
  };
}

export interface SampleQuery {
  question: string;
  responses: Partial<Record<PipelineName, QueryResponse>>;
}

export interface SampleQueries {
  questions: SampleQuery[];
}

export function normalise(question: string): string {
  return question.trim().replace(/\s+/g, " ").toLowerCase();
}

export const NO_SAMPLES =
  "No sample data found. Run make frontend-samples to export the cached answers.";

/** A sample file, or null when it does not exist. The dev server answers a missing file with
 * the app's index.html, so only a JSON response counts. */
async function sampleFile<T>(fetcher: Fetch, url: string): Promise<T | null> {
  const response = await fetcher(url);
  const type = response.headers.get("Content-Type") ?? "";
  if (!response.ok || !type.includes("json")) return null;
  return (await response.json()) as T;
}

export function sampleSource(fetcher: Fetch = fetch, base = "/sample"): DataSource {
  let queries: Promise<SampleQueries> | null = null;
  const load = () => {
    queries ??= sampleFile<SampleQueries>(fetcher, `${base}/queries.json`).then(
      (file) => file ?? Promise.reject(new ApiError(404, NO_SAMPLES)),
    );
    return queries;
  };
  return {
    mode: "sample",
    async health() {
      return { status: "ok", checks: [{ name: "sample", ok: true, detail: "cached answers" }] };
    },
    async query(pipeline, question) {
      const { questions } = await load();
      const match = questions.find((q) => normalise(q.question) === normalise(question));
      const response = match?.responses[pipeline];
      if (!match) {
        throw new ApiError(404, "No cached answer for this question; pick a sample question.");
      }
      if (!response) throw new ApiError(404, `No cached ${pipeline} answer for this question.`);
      return response;
    },
    async sampleQuestions() {
      const { questions } = await load();
      return questions.map((q) => q.question);
    },
    async evaluations() {
      return (await sampleFile<RunInfo[]>(fetcher, `${base}/evaluations.json`)) ?? [];
    },
    async evaluation(name) {
      const url = `${base}/evaluations/${encodeURIComponent(name)}.json`;
      const run = await sampleFile<EvaluationRun>(fetcher, url);
      if (!run) throw new ApiError(404, `No sample data for the run ${name}.`);
      return run;
    },
  };
}
