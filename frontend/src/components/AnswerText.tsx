import { pubmedUrl, splitCitations } from "../format";
import styles from "./AnswerText.module.css";

export function PubMedLink({ pmid, className }: { pmid: string; className?: string }) {
  return (
    <a
      href={pubmedUrl(pmid)}
      target="_blank"
      rel="noreferrer"
      className={className}
      aria-label={`PubMed article ${pmid}`}
    >
      PMID {pmid}
    </a>
  );
}

export function AnswerText({ answer }: { answer: string }) {
  const paragraphs = answer.split(/\n\s*\n/).filter((p) => p.trim());
  return (
    <div className={styles.answer}>
      {paragraphs.map((paragraph, i) => (
        <p key={i}>
          {splitCitations(paragraph).map((part, j) =>
            part.kind === "text" ? (
              part.text
            ) : (
              <PubMedLink key={j} pmid={part.pmid} className={styles.pmid} />
            ),
          )}
        </p>
      ))}
    </div>
  );
}
