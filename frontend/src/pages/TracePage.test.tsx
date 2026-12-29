import { screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { describe, expect, it } from "vitest";
import type { PipelineName } from "../api/types";
import { App } from "../App";
import { fakeSource } from "../test/fakeSource";
import { QUESTION, RESPONSES } from "../test/fixtures";
import { renderWithProviders } from "../test/render";

function sample() {
  return fakeSource("sample", {
    sampleQuestions: async () => [QUESTION],
    query: async (pipeline: PipelineName) => RESPONSES[pipeline],
  });
}

describe("TracePage", () => {
  it("asks for a question before there is a trace", () => {
    renderWithProviders(<App />, { route: "/trace", initialMode: "sample" });

    expect(screen.getByText(/No question asked yet/)).toBeInTheDocument();
    expect(screen.getByRole("link", { name: "Ask one on the query page" })).toHaveAttribute(
      "href",
      "/",
    );
  });

  it("shows the seven steps with decision, reason, time and the final route", async () => {
    renderWithProviders(<App />, { sample: sample(), initialMode: "sample" });
    await userEvent.click(await screen.findByRole("button", { name: QUESTION }));
    await waitFor(() => expect(screen.queryByRole("status")).not.toBeInTheDocument());

    await userEvent.click(screen.getByRole("link", { name: "Agent trace" }));

    const steps = within(screen.getByRole("list", { name: "Agent steps" })).getAllByRole(
      "listitem",
    );
    expect(steps).toHaveLength(7);
    expect(within(steps[3] as HTMLElement).getByRole("heading")).toHaveTextContent("Retrieve");
    expect(steps[3]).toHaveTextContent("Decision: sufficient");
    expect(steps[3]).toHaveTextContent("8 papers above threshold");
    expect(steps[3]).toHaveTextContent("1.2 s (57%)");
    expect(within(steps[4] as HTMLElement).getByRole("heading")).toHaveTextContent("Graph lookup");
    expect(screen.getByText("Graph route")).toBeInTheDocument();
  });
});
