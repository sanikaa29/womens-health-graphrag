import { screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { describe, expect, it } from "vitest";
import { renderWithProviders } from "../test/render";
import { fakeSource } from "../test/fakeSource";
import { App } from "../App";

function pressed(name: string) {
  return screen.getByRole("button", { name }).getAttribute("aria-pressed");
}

describe("Layout", () => {
  it("falls back to sample data when the backend does not answer", async () => {
    const live = fakeSource("live", {
      health: async () => {
        throw new TypeError("Failed to fetch");
      },
    });

    renderWithProviders(<App />, { live, sample: fakeSource("sample") });

    await waitFor(() => expect(screen.queryByText("Checking backend")).not.toBeInTheDocument());
    expect(pressed("Sample")).toBe("true");
    expect(screen.getByText("Data")).toHaveAttribute("title", "the backend is not reachable");
  });

  it("uses the backend when its health check passes, and the toggle switches", async () => {
    renderWithProviders(<App />, { live: fakeSource("live"), sample: fakeSource("sample") });

    await waitFor(() => expect(pressed("Live")).toBe("true"));
    await userEvent.click(screen.getByRole("button", { name: "Sample" }));
    expect(pressed("Sample")).toBe("true");
  });

  it("links the four pages and marks the current one", () => {
    renderWithProviders(<App />, { route: "/graph", initialMode: "sample" });

    const nav = screen.getByRole("navigation", { name: "Pages" });
    const links = Array.from(nav.querySelectorAll("a")).map((a) => a.textContent);
    expect(links).toEqual(["Query", "Agent trace", "Graph", "Evaluation"]);
    expect(screen.getByRole("link", { name: "Graph" })).toHaveAttribute("aria-current", "page");
  });
});
