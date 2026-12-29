import { screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { describe, expect, it, vi } from "vitest";
import type { PipelineName } from "../api/types";
import { ApiError } from "../api/source";
import { App } from "../App";
import { fakeSource } from "../test/fakeSource";
import { QUESTION, RESPONSES } from "../test/fixtures";
import { renderWithProviders } from "../test/render";

function source(failing: PipelineName[] = []) {
  return fakeSource("sample", {
    sampleQuestions: async () => [QUESTION],
    query: vi.fn(async (pipeline: PipelineName) => {
      if (failing.includes(pipeline)) throw new ApiError(503, "The graph pipeline is unavailable");
      return RESPONSES[pipeline];
    }),
  });
}

function column(name: string) {
  return screen.getByRole("region", { name });
}

describe("QueryPage", () => {
  it("asks all three pipelines and shows their answers side by side", async () => {
    const sample = source();
    renderWithProviders(<App />, { sample, initialMode: "sample" });

    await userEvent.click(await screen.findByRole("button", { name: QUESTION }));

    await waitFor(() => expect(screen.queryByRole("status")).not.toBeInTheDocument());
    expect(sample.query).toHaveBeenCalledTimes(3);
    const vector = column("Vector RAG");
    expect(
      within(vector).getAllByRole("link", { name: "PubMed article 10000001" })[0],
    ).toHaveAttribute("href", "https://pubmed.ncbi.nlm.nih.gov/10000001/");
    expect(
      within(vector).getByText("Meta-Analysis, 2024, Journal of Examples"),
    ).toBeInTheDocument();
    expect(within(vector).queryByText(/Findings/)).not.toBeInTheDocument();

    const graph = column("GraphRAG");
    expect(within(graph).getByLabelText("Evidence grade: Conflicting")).toHaveTextContent(
      "Conflicting",
    );
    expect(within(graph).getByText("Supporting (1)")).toBeInTheDocument();
    expect(within(graph).getByText("Contradicting (1)")).toBeInTheDocument();
    expect(within(graph).getByText("Mixed (1)")).toBeInTheDocument();
    expect(within(graph).getByText("“No difference in ovulation.”")).toBeInTheDocument();
    expect(within(graph).getByLabelText("Warnings")).toHaveTextContent("single trial");
    expect(within(graph).getByText("95 ms")).toBeInTheDocument();

    expect(within(column("Agent")).getByText("Graph route")).toBeInTheDocument();
  });

  it("shows a failing pipeline's error in its own column only", async () => {
    renderWithProviders(<App />, { sample: source(["graph"]), initialMode: "sample" });

    await userEvent.type(screen.getByLabelText("Question"), QUESTION);
    await userEvent.click(screen.getByRole("button", { name: "Ask" }));

    expect(await within(column("GraphRAG")).findByRole("alert")).toHaveTextContent(
      "The graph pipeline is unavailable",
    );
    expect(await within(column("Vector RAG")).findByLabelText("Answer")).toBeInTheDocument();
  });

  it("only accepts questions the backend would accept", async () => {
    renderWithProviders(<App />, { sample: source(), initialMode: "sample" });

    const ask = screen.getByRole("button", { name: "Ask" });
    expect(ask).toBeDisabled();
    await userEvent.type(screen.getByLabelText("Question"), "PCOS");
    expect(ask).toBeDisabled();
    await userEvent.type(screen.getByLabelText("Question"), "?");
    expect(ask).toBeEnabled();
  });
});
