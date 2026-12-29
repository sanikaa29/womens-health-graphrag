import { screen, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { describe, expect, it, vi } from "vitest";
import { App } from "../App";
import { evaluationRun, RUNS } from "../test/evaluationFixture";
import { fakeSource } from "../test/fakeSource";
import { renderWithProviders } from "../test/render";

function source() {
  return fakeSource("sample", {
    evaluations: async () => RUNS,
    evaluation: vi.fn(async (name: string) =>
      evaluationRun(name, RUNS.find((r) => r.name === name)?.date ?? ""),
    ),
  });
}

function table(name: string) {
  return screen.getByRole("table", { name });
}

describe("EvaluationPage", () => {
  it("shows the newest run's tables from its summary", async () => {
    const sample = source();
    renderWithProviders(<App />, { route: "/evaluation", sample, initialMode: "sample" });

    expect(await screen.findByLabelText("Run settings")).toHaveTextContent("2026-12-28");
    expect(sample.evaluation).toHaveBeenCalledWith("eval_2026-12-28");
    const byPipeline = table("Metrics by pipeline");
    const graphRow = within(byPipeline).getByRole("row", { name: /^graph/ });
    expect(graphRow).toHaveTextContent("0.91(3)");
    expect(within(table("Metrics by question type")).getAllByRole("row")[1]).toHaveTextContent(
      "factvector-(0)",
    );
    expect(screen.getByText(/9 of 10 correct \(90%\)/)).toBeInTheDocument();
    expect(screen.getByLabelText("Wrong routing decisions")).toHaveTextContent(
      "r03 expected vector",
    );
    expect(screen.getByLabelText("Grades that do not match")).toHaveTextContent(
      "q02 graph: stated High, finding f1 is Moderate",
    );
    expect(screen.getByText("A method note.")).toBeInTheDocument();
  });

  it("switches runs and filters the per-question rows", async () => {
    renderWithProviders(<App />, { route: "/evaluation", sample: source(), initialMode: "sample" });
    await screen.findByLabelText("Run settings");

    await userEvent.selectOptions(screen.getByLabelText("Run"), "pilot_2026-12-24");
    expect(await screen.findByText("2026-12-24")).toBeInTheDocument();

    const perQuestion = table("Scores per question and pipeline");
    expect(within(perQuestion).getAllByRole("row")).toHaveLength(4);
    await userEvent.selectOptions(screen.getByLabelText("Pipeline"), "graph");
    expect(within(perQuestion).getAllByRole("row")).toHaveLength(3);
    await userEvent.selectOptions(screen.getByLabelText("Question type"), "comparison");
    const rows = within(perQuestion).getAllByRole("row");
    expect(rows).toHaveLength(2);
    expect(rows[1]).toHaveTextContent("q02comparisongraphgraphscored0.750.48900 ms");
    expect(screen.getByText("1 of 3 answers")).toBeInTheDocument();
  });

  it("says when there are no runs, and shows a failed load", async () => {
    const empty = fakeSource("sample", { evaluations: async () => [] });
    const { unmount } = renderWithProviders(<App />, {
      route: "/evaluation",
      sample: empty,
      initialMode: "sample",
    });
    expect(await screen.findByText(/No evaluation runs/)).toBeInTheDocument();
    unmount();

    const failing = fakeSource("sample", {
      evaluations: async () => {
        throw new Error("backend down");
      },
    });
    renderWithProviders(<App />, { route: "/evaluation", sample: failing, initialMode: "sample" });
    expect(await screen.findByRole("alert")).toHaveTextContent("backend down");
  });
});
