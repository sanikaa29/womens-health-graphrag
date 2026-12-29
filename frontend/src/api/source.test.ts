import { describe, expect, it, vi } from "vitest";
import { ApiError, liveSource, normalise, sampleSource, type Fetch } from "./source";

function jsonResponse(body: unknown, status = 200): Response {
  return new Response(JSON.stringify(body), {
    status,
    headers: { "Content-Type": "application/json" },
  });
}

describe("liveSource", () => {
  it("posts the question to each pipeline's endpoint under the proxy prefix", async () => {
    const fetcher = vi.fn<Fetch>(async () => jsonResponse({ answer: "ok" }));
    const source = liveSource(fetcher);

    await source.query("graph", "Does letrozole work?");

    const [url, init] = fetcher.mock.calls[0] ?? [];
    expect(url).toBe("/api/query/graphrag");
    expect(init?.method).toBe("POST");
    expect(JSON.parse(String(init?.body))).toEqual({ question: "Does letrozole work?" });
  });

  it("turns an error body into an ApiError with the backend's detail", async () => {
    const fetcher: Fetch = async () =>
      jsonResponse({ detail: "The graph pipeline is unavailable" }, 503);

    const error = await liveSource(fetcher)
      .query("graph", "q?")
      .catch((e: unknown) => e);

    expect(error).toBeInstanceOf(ApiError);
    expect((error as ApiError).status).toBe(503);
    expect((error as ApiError).message).toBe("The graph pipeline is unavailable");
  });
});

it("reads evaluation runs from the API", async () => {
  const fetcher = vi.fn<Fetch>(async () => jsonResponse([]));
  const source = liveSource(fetcher);

  await source.evaluations();
  await source.evaluation("pilot_2026-12-24");

  expect(fetcher.mock.calls.map((call) => call[0])).toEqual([
    "/api/evaluations",
    "/api/evaluations/pilot_2026-12-24",
  ]);
});

describe("sampleSource", () => {
  const file = {
    questions: [
      {
        question: "Does PCOS increase the risk of glaucoma?",
        responses: { vector: { answer: "cached vector" } },
      },
    ],
  };

  it("finds a cached answer whatever the spacing and case", async () => {
    const fetcher = vi.fn<Fetch>(async () => jsonResponse(file));
    const source = sampleSource(fetcher);

    const response = await source.query("vector", "  does pcos increase the risk of   glaucoma? ");

    expect(response.answer).toBe("cached vector");
    expect(await source.sampleQuestions()).toEqual(["Does PCOS increase the risk of glaucoma?"]);
    expect(fetcher).toHaveBeenCalledTimes(1);
  });

  it("says when a question or a pipeline has no cached answer", async () => {
    const source = sampleSource(async () => jsonResponse(file));

    await expect(source.query("vector", "Something else?")).rejects.toThrow(/pick a sample/);
    await expect(source.query("graph", "Does PCOS increase the risk of glaucoma?")).rejects.toThrow(
      "No cached graph answer for this question.",
    );
  });

  it("points to the export target when the sample file is missing", async () => {
    const source = sampleSource(async () => new Response("", { status: 404 }));

    await expect(source.sampleQuestions()).rejects.toThrow(/make frontend-samples/);
  });

  it("treats the dev server's index.html fallback as a missing file", async () => {
    const html = async () =>
      new Response("<!doctype html>", { status: 200, headers: { "Content-Type": "text/html" } });
    const source = sampleSource(html);

    await expect(source.sampleQuestions()).rejects.toThrow(/make frontend-samples/);
    expect(await source.evaluations()).toEqual([]);
    await expect(source.evaluation("pilot")).rejects.toThrow("No sample data for the run pilot.");
  });

  it("reads evaluation runs in the shape the API serves", async () => {
    const fetcher = vi.fn<Fetch>(async () => jsonResponse([{ name: "pilot" }]));

    expect(await sampleSource(fetcher).evaluations()).toEqual([{ name: "pilot" }]);
    await sampleSource(fetcher).evaluation("pilot_2026-12-24");
    expect(fetcher.mock.calls[1]?.[0]).toBe("/sample/evaluations/pilot_2026-12-24.json");
  });
});

it("normalises questions for matching", () => {
  expect(normalise("  A\n  B ")).toBe("a b");
});
