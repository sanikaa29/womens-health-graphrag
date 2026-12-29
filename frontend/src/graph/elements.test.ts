import { describe, expect, it } from "vitest";
import { AGENT, FINDING, GRAPH } from "../test/fixtures";
import { edgeTone, nodeDetail, paperGroups, toElements } from "./elements";

describe("edge tones", () => {
  const groups = paperGroups([FINDING]);
  const stance = (pmid: string, stance: 1 | 0 | -1 | "mixed") => ({
    source: `pmid:${pmid}`,
    target: FINDING.finding_id,
    kind: "stance" as const,
    stance,
  });

  it("colours a stance by the paper's group in the finding, not its raw direction", () => {
    expect(edgeTone(stance("10000001", 1), groups)).toBe("supporting");
    expect(edgeTone(stance("10000002", 0), groups)).toBe("no-effect");
    expect(edgeTone(stance("10000002", -1), groups)).toBe("contradicting");
    expect(edgeTone(stance("10000003", "mixed"), groups)).toBe("mixed");
  });

  it("draws concept edges as structure and paper links by their relation", () => {
    const base = { source: "a", target: "b", stance: null };
    expect(edgeTone({ ...base, kind: "subject" }, groups)).toBe("structure");
    expect(edgeTone({ ...base, kind: "supports" }, groups)).toBe("supporting");
    expect(edgeTone({ ...base, kind: "contradicts" }, groups)).toBe("contradicting");
  });
});

describe("toElements", () => {
  it("turns the subgraph into nodes by kind and toned edges", () => {
    const elements = toElements(GRAPH);

    const nodes = elements.filter((e) => e.group === "nodes");
    const edges = elements.filter((e) => e.group === "edges");
    expect(nodes).toHaveLength(6);
    expect(nodes[0]?.data).toMatchObject({ kind: "finding", grade: "Conflicting" });
    expect(edges.map((e) => e.data.tone)).toEqual([
      "structure",
      "structure",
      "supporting",
      "no-effect",
      "mixed",
    ]);
  });

  it("leaves out paper-to-paper links when asked", () => {
    const linked = {
      ...GRAPH,
      graph: {
        nodes: GRAPH.graph?.nodes ?? [],
        edges: [
          ...(GRAPH.graph?.edges ?? []),
          {
            source: "pmid:10000001",
            target: "pmid:10000002",
            kind: "contradicts" as const,
            stance: null,
          },
        ],
      },
    };
    const edges = (links: boolean) =>
      toElements(linked, { links }).filter((e) => e.group === "edges").length;

    expect(edges(true)).toBe(6);
    expect(edges(false)).toBe(5);
  });

  it("is empty when the answer has no subgraph", () => {
    expect(toElements({ ...AGENT, graph: null })).toEqual([]);
  });
});

describe("nodeDetail", () => {
  it("lists a paper's groups and a concept's findings", () => {
    expect(nodeDetail(GRAPH, "pmid:10000002")?.papers.map((p) => p.group)).toEqual([
      "contradicting",
    ]);
    expect(nodeDetail(GRAPH, "c:a")?.findings).toEqual([FINDING]);
    expect(nodeDetail(GRAPH, FINDING.finding_id)?.finding).toEqual(FINDING);
    expect(nodeDetail(GRAPH, "missing")).toBeNull();
  });
});
