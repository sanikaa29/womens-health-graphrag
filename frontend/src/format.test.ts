import { describe, expect, it } from "vitest";
import { formatMs, formatPercent, splitCitations, stanceLabel } from "./format";

describe("splitCitations", () => {
  it("separates PMID markers from the text around them", () => {
    expect(splitCitations("Letrozole helps [PMID:38030814] [PMID: 29392438].")).toEqual([
      { kind: "text", text: "Letrozole helps " },
      { kind: "pmid", pmid: "38030814" },
      { kind: "text", text: " " },
      { kind: "pmid", pmid: "29392438" },
      { kind: "text", text: "." },
    ]);
  });

  it("leaves an answer without citations whole", () => {
    expect(splitCitations("No evidence.")).toEqual([{ kind: "text", text: "No evidence." }]);
  });
});

describe("formatting", () => {
  it("shows short durations in ms and long ones in seconds", () => {
    expect(formatMs(95.4)).toBe("95 ms");
    expect(formatMs(13067.3)).toBe("13.1 s");
    expect(formatMs(null)).toBe("-");
  });

  it("formats shares and stances", () => {
    expect(formatPercent(0.6129)).toBe("61%");
    expect(stanceLabel(0)).toBe("no effect");
    expect(stanceLabel("mixed")).toBe("mixed");
  });
});
