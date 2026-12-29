import { useMemo, useState } from "react";
import type { PipelineName, QueryResponse } from "../api/types";
import { PubMedLink } from "../components/AnswerText";
import { GradeBadge } from "../components/Badge";
import { EmptyState } from "../components/EmptyState";
import { PageHeader } from "../components/PageHeader";
import { QuestionResult } from "../components/QuestionResult";
import { findingTitle, formatPercent, PIPELINE_LABELS } from "../format";
import { CytoscapeGraph } from "../graph/CytoscapeGraph";
import { EDGE_LEGEND, isPaperLink, LINK_LEGEND, nodeDetail, toElements } from "../graph/elements";
import styles from "./GraphPage.module.css";

const GRAPH_PIPELINES: PipelineName[] = ["graph", "agent"];

const GROUP_LABELS = {
  supporting: "supports",
  contradicting: "contradicts",
  mixed: "is mixed on",
};

function Legend() {
  return (
    <section className={styles.panel} aria-label="Legend">
      <h2>Legend</h2>
      <ul className={styles.legend}>
        {(["finding", "concept", "paper"] as const).map((kind) => (
          <li key={kind}>
            <span className={`${styles.shape} ${styles[kind]}`} aria-hidden="true" />
            {kind === "finding" ? "Finding" : kind === "concept" ? "Concept" : "Paper"}
          </li>
        ))}
        {[...EDGE_LEGEND, ...LINK_LEGEND].map((item) => (
          <li key={item.label}>
            <span
              className={`${styles.line} ${styles[item.tone]} ${item.dashed ? styles.dashed : ""}`}
              aria-hidden="true"
            />
            {item.label}
          </li>
        ))}
      </ul>
    </section>
  );
}

function Detail({ response, selected }: { response: QueryResponse; selected: string | null }) {
  const detail = selected ? nodeDetail(response, selected) : null;
  return (
    <section className={styles.panel} aria-label="Selected node" aria-live="polite">
      <h2>Selected</h2>
      {!detail ? (
        <p className={styles.muted}>Click a finding, concept or paper to see its details.</p>
      ) : detail.node.kind === "finding" ? (
        <>
          <h3>{detail.finding ? findingTitle(detail.finding) : detail.node.label}</h3>
          {detail.finding ? (
            <p>
              <GradeBadge grade={detail.finding.grade} /> agreement{" "}
              {formatPercent(detail.finding.agreement)}, {detail.finding.supporting.length}{" "}
              supporting, {detail.finding.contradicting.length} contradicting,{" "}
              {detail.finding.mixed.length} mixed
            </p>
          ) : null}
        </>
      ) : detail.node.kind === "paper" ? (
        <>
          <h3>{detail.node.label}</h3>
          <PubMedLink pmid={detail.node.id.replace(/^pmid:/, "")} />
          <ul className={styles.detailList}>
            {detail.papers.map(({ finding, group }) => (
              <li key={finding.finding_id}>
                {GROUP_LABELS[group]} {findingTitle(finding)}
              </li>
            ))}
          </ul>
        </>
      ) : (
        <>
          <h3>{detail.node.label}</h3>
          <p className={styles.muted}>Concept in {detail.findings.length} finding(s):</p>
          <ul className={styles.detailList}>
            {detail.findings.map((finding) => (
              <li key={finding.finding_id}>{findingTitle(finding)}</li>
            ))}
          </ul>
        </>
      )}
    </section>
  );
}

function Graph({ response }: { response: QueryResponse }) {
  const [links, setLinks] = useState(false);
  const elements = useMemo(() => toElements(response, { links }), [response, links]);
  const [selected, setSelected] = useState<string | null>(null);
  const graph = response.graph;
  if (!graph || graph.nodes.length === 0) {
    return (
      <EmptyState>
        <p>This answer has no findings subgraph.</p>
      </EmptyState>
    );
  }
  const counts = (kind: string) => graph.nodes.filter((n) => n.kind === kind).length;
  return (
    <>
      <div className={styles.toolbar}>
        <p className={styles.counts}>
          {counts("finding")} findings, {counts("concept")} concepts, {counts("paper")} papers,{" "}
          {graph.edges.length} edges
        </p>
        <label className={styles.counts}>
          <input type="checkbox" checked={links} onChange={(e) => setLinks(e.target.checked)} />{" "}
          Show paper-to-paper links ({graph.edges.filter(isPaperLink).length})
        </label>
      </div>
      <div className={styles.layout}>
        <div className={styles.canvas} aria-label="Findings subgraph" role="img">
          <CytoscapeGraph elements={elements} onSelect={setSelected} />
        </div>
        <div className={styles.side}>
          <Detail response={response} selected={selected} />
          <Legend />
        </div>
      </div>
    </>
  );
}

export function GraphPage() {
  const [pipeline, setPipeline] = useState<PipelineName>("graph");
  return (
    <>
      <PageHeader title="Evidence graph">
        The findings behind the last answer, the concepts they connect and the papers that report on
        them. Edges from papers are coloured by how the paper bears on the finding.
      </PageHeader>
      <div className={styles.toolbar}>
        <div className={styles.toggle} role="group" aria-label="Pipeline">
          {GRAPH_PIPELINES.map((name) => (
            <button
              key={name}
              type="button"
              aria-pressed={pipeline === name}
              onClick={() => setPipeline(name)}
            >
              {PIPELINE_LABELS[name]}
            </button>
          ))}
        </div>
      </div>
      <QuestionResult pipeline={pipeline}>
        {(response) => <Graph key={`${pipeline}-${response.trace_id}`} response={response} />}
      </QuestionResult>
    </>
  );
}
