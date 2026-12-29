import { useEffect, useState, type FormEvent } from "react";
import { PIPELINES } from "../api/source";
import { useDataSource } from "../api/useDataSource";
import { AnswerColumn } from "../components/AnswerColumn";
import { PageHeader } from "../components/PageHeader";
import { useQueryState } from "../query/useQueryState";
import styles from "./QueryPage.module.css";

const MIN_CHARS = 5;
const MAX_CHARS = 500;

export function QueryPage() {
  const { source, mode } = useDataSource();
  const { question, results, ask } = useQueryState();
  const [text, setText] = useState(question);
  const [samples, setSamples] = useState<string[]>([]);
  const [samplesError, setSamplesError] = useState("");

  useEffect(() => {
    let cancelled = false;
    source
      .sampleQuestions()
      .then((questions) => {
        if (cancelled) return;
        setSamples(questions);
        setSamplesError("");
      })
      .catch((error: unknown) => {
        if (!cancelled) setSamplesError(error instanceof Error ? error.message : String(error));
      });
    return () => {
      cancelled = true;
    };
  }, [source]);

  const trimmed = text.trim();
  const valid = trimmed.length >= MIN_CHARS && trimmed.length <= MAX_CHARS;

  function submit(event: FormEvent) {
    event.preventDefault();
    if (valid) ask(trimmed);
  }

  function pick(sample: string) {
    setText(sample);
    ask(sample);
  }

  return (
    <>
      <PageHeader title="Ask a question">
        The same question goes to all three pipelines. GraphRAG and the agent also show the graded
        findings behind their answers.
      </PageHeader>
      <form className={styles.form} onSubmit={submit}>
        <div className={styles.inputRow}>
          <label htmlFor="question" className="visually-hidden">
            Question
          </label>
          <textarea
            id="question"
            className={styles.input}
            value={text}
            maxLength={MAX_CHARS}
            rows={2}
            placeholder="For example: Does letrozole improve ovulation rates compared with clomiphene in PCOS?"
            onChange={(event) => setText(event.target.value)}
            onKeyDown={(event) => {
              if (event.key === "Enter" && !event.shiftKey) submit(event);
            }}
          />
          <button type="submit" className={styles.submit} disabled={!valid}>
            Ask
          </button>
        </div>
        {samples.length > 0 ? (
          <div className={styles.samples}>
            <span>Sample questions:</span>
            {samples.map((sample) => (
              <button
                key={sample}
                type="button"
                className={styles.sample}
                onClick={() => pick(sample)}
              >
                {sample}
              </button>
            ))}
          </div>
        ) : null}
        {mode === "sample" ? (
          <p className={styles.note}>
            Sample mode: answers come from cached responses, so only the sample questions have
            answers.
            {samplesError ? ` ${samplesError}` : ""}
          </p>
        ) : null}
      </form>
      <div className={styles.grid}>
        {PIPELINES.map((pipeline) => (
          <AnswerColumn key={pipeline} pipeline={pipeline} result={results[pipeline]} />
        ))}
      </div>
    </>
  );
}
