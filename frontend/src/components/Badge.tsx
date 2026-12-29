import type { ReactNode } from "react";
import type { Grade } from "../api/types";
import styles from "./Badge.module.css";

export type Tone = "high" | "moderate" | "low" | "conflicting" | "neutral" | "accent";

interface Props {
  tone?: Tone;
  label?: string;
  children: ReactNode;
}

export function Badge({ tone = "neutral", label, children }: Props) {
  return (
    <span className={`${styles.badge} ${styles[tone]}`} aria-label={label}>
      {children}
    </span>
  );
}

const GRADE_TONES: Record<string, Tone> = {
  High: "high",
  Moderate: "moderate",
  Low: "low",
  Conflicting: "conflicting",
};

/** The grade is always written out, so the colour only repeats it. */
export function GradeBadge({ grade }: { grade: Grade }) {
  return (
    <Badge tone={GRADE_TONES[grade] ?? "neutral"} label={`Evidence grade: ${grade}`}>
      {grade}
    </Badge>
  );
}
