import { screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { describe, expect, it, vi } from "vitest";
import type { PipelineName } from "../api/types";
import { App } from "../App";
import { fakeSource } from "../test/fakeSource";
import { AGENT, FINDING, QUESTION, RESPONSES } from "../test/fixtures";
import { renderWithProviders } from "../test/render";

// Cytoscape draws on a canvas, which jsdom does not have; the stand-in exposes node clicks.
vi.mock("../graph/CytoscapeGraph", () => ({
  CytoscapeGraph: ({
    elements,
    onSelect,
  }: {
    elements: { group: string; data: { id: string; label?: string } }[];
    onSelect(id: string | null): void;
  }) => (
    <div>
      {elements
        .filter((e) => e.group === "nodes")
        .map((e) => (
          <button key={e.data.id} type="button" onClick={() => onSelect(e.data.id)}>
            node {e.data.label}
          </button>
        ))}
    </div>
  ),
}));

async function askAndOpenGraph(responses = RESPONSES) {
  const sample = fakeSource("sample", {
    sampleQuestions: async () => [QUESTION],
    query: async (pipeline: PipelineName) => responses[pipeline],
  });
  renderWithProviders(<App />, { sample, initialMode: "sample" });
  await userEvent.click(await screen.findByRole("button", { name: QUESTION }));
  await waitFor(() => expect(screen.queryByRole("status")).not.toBeInTheDocument());
  await userEvent.click(screen.getByRole("link", { name: "Graph" }));
  await screen.findByRole("heading", { name: "Evidence graph" });
}

describe("GraphPage", () => {
  it("shows the subgraph with a legend and details for a clicked node", async () => {
    await askAndOpenGraph();

    expect(screen.getByText("1 findings, 2 concepts, 3 papers, 5 edges")).toBeInTheDocument();
    const legend = screen.getByRole("region", { name: "Legend" });
    expect(legend).toHaveTextContent("Supports the finding");
    expect(legend).toHaveTextContent("Contradicts it");
    expect(legend).toHaveTextContent("Mixed");

    await userEvent.click(screen.getByRole("button", { name: "node PMID 10000002" }));
    const detail = screen.getByRole("region", { name: "Selected node" });
    expect(detail).toHaveTextContent(`contradicts ${FINDING.subject} → ${FINDING.outcome}`);

    await userEvent.click(screen.getByRole("button", { name: /^node Drug A ->/ }));
    expect(within(detail).getByLabelText("Evidence grade: Conflicting")).toBeInTheDocument();
  });

  it("switches to the agent's subgraph and says when there is none", async () => {
    await askAndOpenGraph({ ...RESPONSES, agent: { ...AGENT, graph: null } });

    await userEvent.click(screen.getByRole("button", { name: "Agent" }));

    expect(screen.getByText("This answer has no findings subgraph.")).toBeInTheDocument();
  });
});
