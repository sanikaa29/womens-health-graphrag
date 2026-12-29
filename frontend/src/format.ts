import type { Finding, PipelineName, Route, Stance } from "./api/types";

export const PUBMED_URL = "https://pubmed.ncbi.nlm.nih.gov/";

export function pubmedUrl(pmid: string): string {
  return `${PUBMED_URL}${pmid}/`;
}

export const PIPELINE_LABELS: Record<PipelineName, string> = {
  vector: "Vector RAG",
  graph: "GraphRAG",
  agent: "Agent",
};

export const ROUTE_LABELS: Record<Route, string> = {
  vector: "Vector route",
  graph: "Graph route",
  abstain: "Abstained",
  safety: "Safety refusal",
};

export function formatMs(ms: number | null | undefined): string {
  if (ms === null || ms === undefined) return "-";
  if (ms < 1000) return `${Math.round(ms)} ms`;
  return `${(ms / 1000).toFixed(1)} s`;
}

export function formatNumber(value: number | null | undefined, digits = 2): string {
  return value === null || value === undefined ? "-" : value.toFixed(digits);
}

export function formatPercent(value: number | null | undefined): string {
  return value === null || value === undefined ? "-" : `${Math.round(value * 100)}%`;
}

export const DIRECTION_LABELS: Record<string, string> = {
  "1": "increase or improvement",
  "0": "no effect",
  "-1": "decrease or worsening",
};

export function stanceLabel(stance: Stance | null): string {
  if (stance === "mixed") return "mixed";
  if (stance === null) return "-";
  return DIRECTION_LABELS[String(stance)] ?? String(stance);
}

const PMID = /\[PMID:\s*(\d+)\]/g;

export type AnswerPart = { kind: "text"; text: string } | { kind: "pmid"; pmid: string };

/** Splits an answer into text and the [PMID:n] markers it cites. */
export function splitCitations(answer: string): AnswerPart[] {
  const parts: AnswerPart[] = [];
  let last = 0;
  for (const match of answer.matchAll(PMID)) {
    const index = match.index ?? 0;
    if (index > last) parts.push({ kind: "text", text: answer.slice(last, index) });
    parts.push({ kind: "pmid", pmid: match[1] ?? "" });
    last = index + match[0].length;
  }
  if (last < answer.length) parts.push({ kind: "text", text: answer.slice(last) });
  return parts;
}

export function findingTitle(finding: Finding): string {
  const base = `${finding.subject} → ${finding.outcome}`;
  return finding.comparator ? `${base} vs ${finding.comparator}` : base;
}

export function stepLabel(node: string): string {
  const words = node.replace(/_/g, " ");
  return words.charAt(0).toUpperCase() + words.slice(1);
}
