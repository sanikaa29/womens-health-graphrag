import type { Finding, FindingPaper } from "../api/types";
import { DIRECTION_LABELS, findingTitle, formatPercent, stanceLabel } from "../format";
import { PubMedLink } from "./AnswerText";
import { GradeBadge } from "./Badge";
import styles from "./FindingCard.module.css";

const GROUPS = [
  { key: "supporting", label: "Supporting" },
  { key: "contradicting", label: "Contradicting" },
  { key: "mixed", label: "Mixed" },
] as const;

function PaperList({ papers, showStance }: { papers: FindingPaper[]; showStance: boolean }) {
  return (
    <ul className={styles.papers}>
      {papers.map((paper) => (
        <li key={paper.pmid} className={styles.paper}>
          <PubMedLink pmid={paper.pmid} />{" "}
          <span className={styles.paperMeta}>
            {paper.study_type}
            {paper.year ? `, ${paper.year}` : ""}
            {showStance ? `, ${stanceLabel(paper.stance)}` : ""}
          </span>
          {paper.quote ? <blockquote className={styles.quote}>“{paper.quote}”</blockquote> : null}
        </li>
      ))}
    </ul>
  );
}

export function FindingCard({ finding }: { finding: Finding }) {
  const direction = finding.direction === null ? null : DIRECTION_LABELS[String(finding.direction)];
  return (
    <article className={styles.card} aria-label={findingTitle(finding)}>
      <div className={styles.head}>
        <h4 className={styles.title}>{findingTitle(finding)}</h4>
        <GradeBadge grade={finding.grade} />
      </div>
      <p className={styles.meta}>
        {finding.claim_type.replace(/_/g, " ")}
        {direction ? `, ${direction}` : ""}, agreement {formatPercent(finding.agreement)}
      </p>
      {GROUPS.map(({ key, label }) => {
        const papers = finding[key];
        if (papers.length === 0) return null;
        return (
          <details
            key={key}
            className={styles.group}
            open={key !== "supporting" || papers.length <= 3}
          >
            <summary>
              <span className={`${styles.marker} ${styles[key]}`} aria-hidden="true" />
              {label} ({papers.length})
            </summary>
            <PaperList papers={papers} showStance={key === "contradicting"} />
          </details>
        );
      })}
    </article>
  );
}
