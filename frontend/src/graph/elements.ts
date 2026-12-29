import type { ElementDefinition } from "cytoscape";
import type { Finding, GraphEdge, GraphNode, QueryResponse } from "../api/types";

/** How a stance edge is drawn: by the group the finding puts the paper in. */
export type EdgeTone = "supporting" | "contradicting" | "mixed" | "no-effect" | "structure";

export const EDGE_LEGEND: { tone: EdgeTone; label: string; dashed?: boolean }[] = [
  { tone: "supporting", label: "Supports the finding" },
  { tone: "contradicting", label: "Contradicts it" },
  { tone: "no-effect", label: "Found no effect against an effect" },
  { tone: "mixed", label: "Mixed" },
  { tone: "structure", label: "Finding to its concepts" },
];

export const LINK_LEGEND = [
  { tone: "supporting" as const, label: "Paper supports paper", dashed: true },
  { tone: "contradicting" as const, label: "Paper contradicts paper", dashed: true },
];

type Group = "supporting" | "contradicting" | "mixed";

export function paperGroups(findings: Finding[]): Map<string, Group> {
  const groups = new Map<string, Group>();
  for (const finding of findings) {
    for (const group of ["supporting", "contradicting", "mixed"] as const) {
      for (const paper of finding[group]) {
        groups.set(`pmid:${paper.pmid}|${finding.finding_id}`, group);
      }
    }
  }
  return groups;
}

export function edgeTone(edge: GraphEdge, groups: Map<string, Group>): EdgeTone {
  if (edge.kind === "supports") return "supporting";
  if (edge.kind === "contradicts") return "contradicting";
  if (edge.kind !== "stance") return "structure";
  const group = groups.get(`${edge.source}|${edge.target}`);
  if (group === "contradicting" && edge.stance === 0) return "no-effect";
  if (group) return group;
  return edge.stance === "mixed" ? "mixed" : "structure";
}

export interface NodeDetail {
  node: GraphNode;
  finding?: Finding;
  /** For a paper: its group in each finding it reports on. */
  papers: { finding: Finding; group: Group }[];
  /** For a concept: the findings it takes part in. */
  findings: Finding[];
}

export function nodeDetail(response: QueryResponse, id: string): NodeDetail | null {
  const node = response.graph?.nodes.find((n) => n.id === id);
  if (!node) return null;
  const findings = response.findings ?? [];
  const detail: NodeDetail = { node, papers: [], findings: [] };
  if (node.kind === "finding") {
    detail.finding = findings.find((f) => f.finding_id === id);
  } else if (node.kind === "paper") {
    const pmid = id.replace(/^pmid:/, "");
    for (const finding of findings) {
      for (const group of ["supporting", "contradicting", "mixed"] as const) {
        if (finding[group].some((p) => p.pmid === pmid)) detail.papers.push({ finding, group });
      }
    }
  } else {
    const linked = new Set(
      (response.graph?.edges ?? []).filter((e) => e.target === id).map((e) => e.source),
    );
    detail.findings = findings.filter((f) => linked.has(f.finding_id));
  }
  return detail;
}

export function isPaperLink(edge: GraphEdge): boolean {
  return edge.kind === "supports" || edge.kind === "contradicts";
}

export function toElements(response: QueryResponse, { links = true } = {}): ElementDefinition[] {
  const graph = response.graph;
  if (!graph) return [];
  const groups = paperGroups(response.findings ?? []);
  const grades = new Map((response.findings ?? []).map((f) => [f.finding_id, f.grade]));
  const nodes: ElementDefinition[] = graph.nodes.map((node) => ({
    group: "nodes",
    data: { id: node.id, label: node.label, kind: node.kind, grade: grades.get(node.id) ?? "" },
    classes: node.kind,
  }));
  const ids = new Set(graph.nodes.map((n) => n.id));
  const edges: ElementDefinition[] = graph.edges
    .filter((edge) => ids.has(edge.source) && ids.has(edge.target))
    .filter((edge) => links || !isPaperLink(edge))
    .map((edge, index) => {
      const tone = edgeTone(edge, groups);
      const link = isPaperLink(edge);
      return {
        group: "edges",
        data: { id: `e${index}`, source: edge.source, target: edge.target, kind: edge.kind, tone },
        classes: link ? `${tone} link` : tone,
      };
    });
  return [...nodes, ...edges];
}
