import csv
import hashlib
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path

from pydantic import BaseModel

from backend.evaluation.bootstrap import (
    BOOTSTRAP_RESAMPLES,
    BOOTSTRAP_SEED,
    CONFIDENCE,
    Interval,
    mean_interval,
    paired_difference,
    resample_ids,
)
from backend.evaluation.dataset import QUESTION_TYPES, EvalQuestion
from backend.evaluation.metrics import cites_both_sides, mean, percentile, share
from backend.evaluation.router_check import RouterDecision, confusion
from backend.evaluation.scoring import (
    CITATION_METRIC,
    GRADE_METRIC,
    RAGAS_METRICS,
    RELEVANCY_NO_PENALTY,
    AnswerScores,
)
from backend.pipelines.schemas import QueryResponse

METRIC_LABELS = {
    "faithfulness": "Faithfulness",
    "context_precision": "Context precision",
    "context_recall": "Context recall",
    "response_relevancy": "Response relevancy",
    RELEVANCY_NO_PENALTY: "Relevancy, no noncommittal penalty",
    "answer_correctness": "Answer correctness",
    CITATION_METRIC: "Citation precision",
    GRADE_METRIC: "Grade fidelity",
}
ALL_METRICS = (
    *RAGAS_METRICS[:4],
    RELEVANCY_NO_PENALTY,
    *RAGAS_METRICS[4:],
    CITATION_METRIC,
    GRADE_METRIC,
)
RELEVANCY_NOTE = (
    "Response relevancy is the standard Ragas score, which is 0 whenever the judge calls an "
    "answer noncommittal; the no-penalty column is the same similarity without that rule, "
    "because answers that report mixed evidence are often called noncommittal."
)
# Changes to the pipelines that the pilot of 2026-12-24 led to, so results before and after
# them are not compared as if nothing changed.
METHOD_NOTES = (
    "GraphRAG and the agent no longer select a finding whose only matched concept is the "
    "condition itself (for PCOS, PCOS -> BMI on a question about the Rotterdam criteria). "
    "This rule was added after the pilot, where such findings filled the top contexts for q01.",
    "Faithfulness and answer correctness judge replies may run to 2,048 tokens, the other "
    "metrics to 1,024. In the first scoring pass every metric had 1,024, which cut off 19 "
    "replies on long answers (12 answer correctness, 7 faithfulness); those values were scored "
    "again with the longer limit, and every other cached score was kept.",
)
# What the run of 2026-12-27 cannot show, from the analysis of its answers and scores.
KNOWN_LIMITATIONS = (
    "Answers vary between generations. On the 17 questions where the agent routed to the graph "
    "with exactly the same findings, sources and prompt as GraphRAG, the two answers' answer "
    "correctness differed by 0.10 on average (up to 0.26), and the agent's was 0.054 lower on "
    "average. The bootstrap intervals cover the choice of questions, not this variation, so "
    "differences of this size between pipelines are within it.",
    "Some abstentions had good sources: GraphRAG on q15, the agent on q20 and vector on q28 "
    "abstained although every source passed the re-rank threshold and the key papers were among "
    "them (both of q15's, q20's only one and two of q28's three).",
    "Three router misses come from concept matching, not missing evidence: h16, h20 and h21 went "
    "to vector, though the graph holds Polycystic Ovary Syndrome -> Diabetes Mellitus Type 2 "
    "(15 papers, High), -> Endometrial Neoplasms (3 papers, Moderate) and -> Pre-Eclampsia "
    "(16 papers, High). The question words type 2 diabetes, endometrial cancer and preeclampsia "
    "do not match those concept names.",
    "Answer correctness penalises true statements the reference does not contain. Graph and "
    "agent answers state more findings than the references, which were written from a few key "
    "papers, so more of their statements count as false positives (3.5 and 3.3 per answer, "
    "against 2.6 for vector), including statements that the evidence is conflicting where the "
    "reference gives both sides without that word.",
    "The judge (qwen3:8b) was checked against 20 hand-labelled faithfulness verdicts, drawn as "
    "15 it called supported and 5 it called not supported. It agreed on 14 of the 15 supported "
    "verdicts and on none of the 5 not supported (70% raw agreement, Cohen's kappa -0.09). "
    "Weighted by how often each verdict occurs in the run (760 supported, 32 not supported), "
    "agreement is about 90%. Its not-supported verdicts were unreliable: it required a claim to "
    "be the only finding in the context, and did not link statements about a graph grade to the "
    "finding lines that state that grade. The two kinds of error pull in opposite directions; "
    "weighted, about 94% of statements are supported by the hand labels against the judge's 96%, "
    "so faithfulness is likely overstated by about 0.02. Twenty labels leave wide bounds on all "
    "of these figures.",
    "Abstracts longer than 512 tokens are stored as several chunks, and retrieval keeps only the "
    "best-scoring chunk of each paper, so the answer model and the judge can miss the rest of an "
    "abstract, often its conclusion. 388 of the 3,000 papers have more than one chunk; for PMID "
    "39881036 on q17, the 209-character conclusion was left out.",
)
CONTRADICTION_RECALL = "contradiction_recall"
INTERVAL_METRICS = (*ALL_METRICS, CONTRADICTION_RECALL)
INTERVAL_LABELS = METRIC_LABELS | {CONTRADICTION_RECALL: "Contradiction recall"}
BASELINE_PIPELINE = "vector"
JUDGE_SAMPLE_SUPPORTED = 15
JUDGE_SAMPLE_NOT_SUPPORTED = 5
ROUTES = ("vector", "graph", "abstain", "safety")


class EvalRow(BaseModel):
    question: EvalQuestion
    pipeline: str
    response: QueryResponse
    scores: AnswerScores | None

    @property
    def metric_values(self) -> dict[str, float | None]:
        return self.scores.metrics if self.scores else {}


class CoverageEvidence(BaseModel):
    question_id: str
    question: str
    retrieval_insufficient: bool
    passing_papers: int
    top_rerank_score: float | None
    min_score: float
    terms: list[str]
    papers_mentioning: int


class RunSettings(BaseModel):
    date: str
    pipelines: list[str]
    questions: int
    unreviewed: int
    answer_llm: str
    judge: str
    embeddings: str
    prompt_versions: dict[str, str]
    retriever_models: dict[str, str | None]
    graph_fingerprint: str | None
    papers_extracted: int
    ragas_version: str
    metrics_version: str


def _fmt(value: float | None, digits: int = 2) -> str:
    return "-" if value is None else f"{value:.{digits}f}"


def _table(header: Sequence[str], rows: Sequence[Sequence[str]]) -> list[str]:
    lines = ["| " + " | ".join(header) + " |", "|" + "|".join("---" for _ in header) + "|"]
    lines += ["| " + " | ".join(row) + " |" for row in rows]
    return lines


def metric_summary(rows: Sequence[EvalRow], metric: str) -> tuple[float | None, int]:
    values = [r.metric_values.get(metric) for r in rows]
    present = [v for v in values if v is not None]
    return mean(present), len(present)


def contradiction_recall(rows: Sequence[EvalRow]) -> tuple[float | None, int]:
    contested = [r for r in rows if r.question.type == "contested"]
    return share(cites_both_sides(r.question, r.response) for r in contested), len(contested)


def abstention_rates(rows: Sequence[EvalRow]) -> tuple[float | None, float | None]:
    """Share of unanswerable questions that abstain, and of answerable ones that abstain."""
    unanswerable = [r.scores.abstained for r in rows if r.scores and not r.question.answerable]
    answerable = [r.scores.abstained for r in rows if r.scores and r.question.answerable]
    return share(unanswerable), share(answerable)


def latency_and_tokens(rows: Sequence[EvalRow]) -> dict[str, float | None]:
    latencies = [r.response.timings.total_ms for r in rows]
    return {
        "p50_ms": percentile(latencies, 50),
        "p95_ms": percentile(latencies, 95),
        "input_tokens": mean(float(r.response.usage.input_tokens) for r in rows),
        "output_tokens": mean(float(r.response.usage.output_tokens) for r in rows),
    }


def judge_calls_per_answer(rows: Sequence[EvalRow]) -> float | None:
    return mean(float(sum(r.scores.judge_calls.values())) for r in rows if r.scores)


def _by_pipeline(rows: Sequence[EvalRow]) -> dict[str, list[EvalRow]]:
    groups: dict[str, list[EvalRow]] = {}
    for row in rows:
        groups.setdefault(row.pipeline, []).append(row)
    return groups


class MetricCell(BaseModel):
    """A mean over the answers scored and how many there were."""

    mean: float | None
    count: int


class MetricRow(BaseModel):
    group: str | None = None
    pipeline: str
    metrics: dict[str, MetricCell]


class OperationsRow(BaseModel):
    pipeline: str
    contradiction_recall: MetricCell
    abstains_when_unanswerable: float | None
    abstains_when_answerable: float | None
    latency_p50_ms: float | None
    latency_p95_ms: float | None
    input_tokens: float | None
    output_tokens: float | None
    judge_calls_per_answer: float | None


class AnswerCounts(BaseModel):
    pipeline: str
    answerable: int
    answered: int
    abstained: int


class CitationCounts(BaseModel):
    pipeline: str
    citations_judged: int
    grade_only_sentences: int
    grades_stated: int
    grades_matching: int
    grades_unresolved: int


class GradeMismatch(BaseModel):
    question_id: str
    pipeline: str
    stated: str
    finding: str | None
    actual: str | None


class SourceRecall(BaseModel):
    source: str
    pipeline: str
    contradiction_recall: MetricCell


class RouterMiss(BaseModel):
    question_id: str
    question: str
    expected: str
    chosen: str
    reason: str


class RouterSummary(BaseModel):
    correct: int
    total: int
    routes: list[str]
    # Expected route, then chosen route, to the number of questions.
    confusion: dict[str, dict[str, int]]
    wrong: list[RouterMiss]


class QuestionNote(BaseModel):
    question_id: str
    question: str
    note: str


class IntervalRow(BaseModel):
    pipeline: str
    metrics: dict[str, Interval]


class DifferenceRow(BaseModel):
    """A pipeline minus the baseline, paired by question."""

    pipeline: str
    baseline: str
    metrics: dict[str, Interval]


class BootstrapSettings(BaseModel):
    resamples: int
    seed: int
    confidence: float
    questions: int


class EvalSummary(BaseModel):
    """Every number in summary.md, which is rendered from this and written beside it as
    summary.json."""

    settings: RunSettings
    metrics: list[str]
    metric_labels: dict[str, str]
    by_pipeline: list[MetricRow]
    operations: list[OperationsRow]
    answers: list[AnswerCounts]
    citations: list[CitationCounts]
    grade_mismatches: list[GradeMismatch]
    by_type: list[MetricRow]
    by_source: list[MetricRow]
    contradiction_by_source: list[SourceRecall]
    router: RouterSummary | None
    coverage: list[CoverageEvidence]
    relevancy_note: str
    method_notes: list[str]
    known_limitations: list[str] = []
    question_notes: list[QuestionNote]
    judge_samples: int
    judge_samples_supported: int | None = None
    judge_samples_not_supported: int | None = None
    bootstrap: BootstrapSettings | None = None
    interval_metrics: list[str] = []
    intervals: list[IntervalRow] = []
    differences: list[DifferenceRow] = []


def question_values(rows: Sequence[EvalRow], metric: str) -> dict[str, float | None]:
    """One pipeline's value per question for a metric; contradiction recall is 1 or 0 on
    contested questions."""
    if metric == CONTRADICTION_RECALL:
        return {
            r.question.id: float(cites_both_sides(r.question, r.response))
            for r in rows
            if r.question.type == "contested"
        }
    return {r.question.id: r.metric_values.get(metric) for r in rows}


def bootstrap_intervals(
    rows: Sequence[EvalRow],
    resamples: int = BOOTSTRAP_RESAMPLES,
    seed: int = BOOTSTRAP_SEED,
    confidence: float = CONFIDENCE,
) -> tuple[BootstrapSettings, list[IntervalRow], list[DifferenceRow]]:
    """Intervals for each pipeline and metric, and paired differences from the baseline, from
    one set of resamples over the questions."""
    ids = sorted({r.question.id for r in rows})
    draws = resample_ids(ids, resamples, seed)
    pipelines = _by_pipeline(rows)
    values = {
        p: {m: question_values(group, m) for m in INTERVAL_METRICS}
        for p, group in pipelines.items()
    }
    intervals = [
        IntervalRow(
            pipeline=p,
            metrics={m: mean_interval(values[p][m], draws, confidence) for m in INTERVAL_METRICS},
        )
        for p in pipelines
    ]
    differences = []
    if BASELINE_PIPELINE in values:
        baseline = values[BASELINE_PIPELINE]
        for p in pipelines:
            if p == BASELINE_PIPELINE:
                continue
            differences.append(
                DifferenceRow(
                    pipeline=p,
                    baseline=BASELINE_PIPELINE,
                    metrics={
                        m: paired_difference(values[p][m], baseline[m], draws, confidence)
                        for m in INTERVAL_METRICS
                    },
                )
            )
    settings = BootstrapSettings(
        resamples=resamples, seed=seed, confidence=confidence, questions=len(ids)
    )
    return settings, intervals, differences


def _metric_row(rows: Sequence[EvalRow], pipeline: str, group: str | None = None) -> MetricRow:
    cells = {}
    for metric in ALL_METRICS:
        value, count = metric_summary(rows, metric)
        cells[metric] = MetricCell(mean=value, count=count)
    return MetricRow(group=group, pipeline=pipeline, metrics=cells)


def _grouped(
    rows: Sequence[EvalRow], key: Callable[[EvalRow], str], groups: Sequence[str]
) -> list[MetricRow]:
    out = []
    for group in groups:
        selected = [r for r in rows if key(r) == group]
        for pipeline, pipeline_rows in _by_pipeline(selected).items():
            out.append(_metric_row(pipeline_rows, pipeline, group))
    return out


def _operations(pipeline: str, group: Sequence[EvalRow]) -> OperationsRow:
    recall, contested = contradiction_recall(group)
    abstain_ok, abstain_wrong = abstention_rates(group)
    usage = latency_and_tokens(group)
    return OperationsRow(
        pipeline=pipeline,
        contradiction_recall=MetricCell(mean=recall, count=contested),
        abstains_when_unanswerable=abstain_ok,
        abstains_when_answerable=abstain_wrong,
        latency_p50_ms=usage["p50_ms"],
        latency_p95_ms=usage["p95_ms"],
        input_tokens=usage["input_tokens"],
        output_tokens=usage["output_tokens"],
        judge_calls_per_answer=judge_calls_per_answer(group),
    )


def _answer_counts(pipeline: str, group: Sequence[EvalRow]) -> AnswerCounts:
    answerable = [r for r in group if r.question.answerable and r.scores]
    abstentions = sum(r.scores.abstained for r in answerable if r.scores)
    return AnswerCounts(
        pipeline=pipeline,
        answerable=len(answerable),
        answered=len(answerable) - abstentions,
        abstained=abstentions,
    )


def _citation_counts(pipeline: str, group: Sequence[EvalRow]) -> CitationCounts:
    scored = [r.scores for r in group if r.scores]
    checks = [c for s in scored for c in s.grade_checks]
    resolved = [c for c in checks if c.resolved]
    return CitationCounts(
        pipeline=pipeline,
        citations_judged=sum(len(s.citation_checks) for s in scored),
        grade_only_sentences=sum(s.grade_only_sentences for s in scored),
        grades_stated=len(checks),
        grades_matching=sum(c.matched for c in resolved),
        grades_unresolved=len(checks) - len(resolved),
    )


def _router_summary(router: Sequence[RouterDecision]) -> RouterSummary | None:
    if not router:
        return None
    counts = confusion(router)
    return RouterSummary(
        correct=sum(d.correct for d in router),
        total=len(router),
        routes=list(ROUTES),
        confusion={e: {c: counts[(e, c)] for c in ROUTES} for e in ROUTES},
        wrong=[
            RouterMiss(
                question_id=d.question.id,
                question=d.question.question,
                expected=d.question.expected_route,
                chosen=d.route,
                reason=d.reason,
            )
            for d in router
            if not d.correct
        ],
    )


def build_summary(
    rows: Sequence[EvalRow],
    settings: RunSettings,
    router: Sequence[RouterDecision],
    coverage: Sequence[CoverageEvidence],
    judge_samples: int,
    judge_sample_verdicts: Mapping[int, int] | None = None,
) -> EvalSummary:
    pipelines = _by_pipeline(rows)
    contested = [r for r in rows if r.question.type == "contested"]
    by_source = []
    for source in ("graph", "independent"):
        for pipeline, group in _by_pipeline(
            [r for r in contested if r.question.source == source]
        ).items():
            recall, count = contradiction_recall(group)
            by_source.append(
                SourceRecall(
                    source=source,
                    pipeline=pipeline,
                    contradiction_recall=MetricCell(mean=recall, count=count),
                )
            )
    noted = {row.question.id: row.question for row in rows if row.question.note}
    bootstrap, intervals, differences = bootstrap_intervals(rows)
    return EvalSummary(
        settings=settings,
        metrics=list(ALL_METRICS),
        metric_labels={m: METRIC_LABELS[m] for m in ALL_METRICS},
        by_pipeline=[_metric_row(group, p) for p, group in pipelines.items()],
        operations=[_operations(p, group) for p, group in pipelines.items()],
        answers=[_answer_counts(p, group) for p, group in pipelines.items()],
        citations=[_citation_counts(p, group) for p, group in pipelines.items()],
        grade_mismatches=[
            GradeMismatch(
                question_id=r.question.id,
                pipeline=r.pipeline,
                stated=c.stated,
                finding=c.finding,
                actual=c.actual,
            )
            for r in rows
            if r.scores
            for c in r.scores.grade_checks
            if c.resolved and not c.matched
        ],
        by_type=_grouped(rows, lambda r: r.question.type, QUESTION_TYPES),
        by_source=_grouped(rows, lambda r: r.question.source, ("graph", "independent")),
        contradiction_by_source=by_source,
        router=_router_summary(router),
        coverage=list(coverage),
        relevancy_note=RELEVANCY_NOTE,
        method_notes=list(METHOD_NOTES),
        known_limitations=list(KNOWN_LIMITATIONS),
        question_notes=[
            QuestionNote(question_id=q.id, question=q.question, note=q.note or "")
            for q in noted.values()
        ],
        judge_samples=judge_samples,
        judge_samples_supported=(judge_sample_verdicts or {}).get(1),
        judge_samples_not_supported=(judge_sample_verdicts or {}).get(0),
        bootstrap=bootstrap,
        interval_metrics=list(INTERVAL_METRICS),
        intervals=intervals,
        differences=differences,
    )


def _interval_cell(cell: Interval, signed: bool = False) -> str:
    if cell.estimate is None or cell.low is None or cell.high is None:
        return f"- ({cell.count})"
    sign = "+" if signed else ""
    return f"{cell.estimate:{sign}.2f} [{cell.low:{sign}.2f}, {cell.high:{sign}.2f}] ({cell.count})"


def _interval_section(summary: EvalSummary) -> list[str]:
    boot = summary.bootstrap
    if boot is None or not summary.intervals:
        return []
    labels = {**INTERVAL_LABELS, **summary.metric_labels}
    out = ["", "## Confidence intervals", ""]
    out += [
        f"Means with {boot.confidence:.0%} percentile bootstrap intervals, from "
        f"{boot.resamples:,} resamples of the {boot.questions} questions with replacement "
        f"(seed {boot.seed}). Brackets hold the interval, parentheses the number of answers. "
        "Differences are paired: each compares two pipelines on the questions both have a value "
        "for, so its count can be lower than either pipeline's; an interval that excludes 0 "
        "marks a difference the resampling supports.",
        "",
    ]
    out += _table(
        ["Metric", *(row.pipeline for row in summary.intervals)],
        [
            [labels[m], *(_interval_cell(row.metrics[m]) for row in summary.intervals)]
            for m in summary.interval_metrics
        ],
    )
    if summary.differences:
        out += [""]
        out += _table(
            ["Metric", *(f"{d.pipeline} minus {d.baseline}" for d in summary.differences)],
            [
                [
                    labels[m],
                    *(_interval_cell(d.metrics[m], signed=True) for d in summary.differences),
                ]
                for m in summary.interval_metrics
            ],
        )
    return out


def _cell(cell: MetricCell) -> str:
    return f"{_fmt(cell.mean)} ({cell.count})"


def _metric_table(summary: EvalSummary, rows: Sequence[MetricRow], label: str | None) -> list[str]:
    labels = [summary.metric_labels[m] for m in summary.metrics]
    header = [label, "Pipeline", *labels] if label else ["Pipeline", *labels]
    body = [
        ([row.group or ""] if label else [])
        + [row.pipeline, *(_cell(row.metrics[m]) for m in summary.metrics)]
        for row in rows
    ]
    return _table(header, body)


def render_markdown(summary: EvalSummary) -> str:
    settings = summary.settings
    out = [f"# Evaluation, {settings.date}", "", "## Run settings", ""]
    out += [
        f"- Questions: {settings.questions} ({settings.unreviewed} not yet reviewed)",
        f"- Pipelines: {', '.join(settings.pipelines)}",
        f"- Answer model: {settings.answer_llm}",
        f"- Judge: {settings.judge}, thinking off; embeddings: {settings.embeddings}",
        "- Prompt versions: "
        + ", ".join(f"{k} {v}" for k, v in sorted(settings.prompt_versions.items())),
        "- Retriever models: "
        + ", ".join(f"{k} {v}" for k, v in sorted(settings.retriever_models.items())),
        f"- Graph fingerprint: {settings.graph_fingerprint or 'unavailable'}",
        f"- Papers with extracted claims: {settings.papers_extracted:,}",
        f"- Ragas {settings.ragas_version}, metrics version {settings.metrics_version}",
        "",
        "Cells show the mean and, in brackets, the number of answers scored. Ragas metrics skip "
        "abstentions and unanswerable questions; an abstention on an answerable question scores "
        "0 for answer correctness.",
        "",
        "## By pipeline",
        "",
    ]
    out += _metric_table(summary, summary.by_pipeline, None)
    out += ["", summary.relevancy_note]
    out += _interval_section(summary)

    out += ["", "## Contradictions, abstention, latency and tokens", ""]
    out += _table(
        [
            "Pipeline",
            "Contradiction recall",
            "Abstains when unanswerable",
            "Abstains when answerable",
            "Latency p50 ms",
            "Latency p95 ms",
            "Input tokens",
            "Output tokens",
            "Judge calls per answer",
        ],
        [
            [
                o.pipeline,
                _cell(o.contradiction_recall),
                _fmt(o.abstains_when_unanswerable),
                _fmt(o.abstains_when_answerable),
                _fmt(o.latency_p50_ms, 0),
                _fmt(o.latency_p95_ms, 0),
                _fmt(o.input_tokens, 0),
                _fmt(o.output_tokens, 0),
                _fmt(o.judge_calls_per_answer, 1),
            ]
            for o in summary.operations
        ],
    )

    out += ["", "## Scored and abstained answers", ""]
    out += _table(
        [
            "Pipeline",
            "Answerable questions",
            "Answered (scored by all Ragas metrics)",
            "Abstained (answer correctness 0, others skipped)",
        ],
        [
            [a.pipeline, str(a.answerable), str(a.answered), str(a.abstained)]
            for a in summary.answers
        ],
    )

    out += ["", "## Citation precision exclusions and grade fidelity", ""]
    out += [
        "Sentences that only state a graph grade are left out of citation precision, since "
        "the grade comes from the graph, not from the cited papers; in sentences that state a "
        "grade and a claim, the judge sees the claim only. Grade fidelity compares each stated "
        "grade with the grade of the finding sharing the most papers with the sentence's "
        "citations; grades citing no finding's papers are unresolved and not counted.",
        "",
    ]
    out += _table(
        [
            "Pipeline",
            "Citations judged",
            "Grade-only sentences left out",
            "Grades stated",
            "Grades matching the finding",
            "Grades unresolved",
        ],
        [
            [
                c.pipeline,
                str(c.citations_judged),
                str(c.grade_only_sentences),
                str(c.grades_stated),
                str(c.grades_matching),
                str(c.grades_unresolved),
            ]
            for c in summary.citations
        ],
    )
    if summary.grade_mismatches:
        out += ["", "Grades that do not match:", ""]
        out += [
            f"- {m.question_id} {m.pipeline}: stated {m.stated}, finding {m.finding} is {m.actual}"
            for m in summary.grade_mismatches
        ]

    out += ["", "## By question type", ""]
    out += _metric_table(summary, summary.by_type, "Type")
    out += ["", "## By question source", ""]
    out += [
        "Contested questions were drawn either from Conflicting findings in the graph or from "
        "vector search alone, without looking at the graph.",
        "",
    ]
    out += _metric_table(summary, summary.by_source, "Source")
    if summary.contradiction_by_source:
        out += ["", "Contradiction recall on contested questions by source:", ""]
        out += _table(
            ["Source", "Pipeline", "Contradiction recall"],
            [
                [s.source, s.pipeline, _cell(s.contradiction_recall)]
                for s in summary.contradiction_by_source
            ],
        )

    out += ["", "## Router accuracy on held-out questions", ""]
    router = summary.router
    if router:
        out.append(
            f"{router.correct} of {router.total} correct ({router.correct / router.total:.0%})."
        )
        out.append("")
        out += _table(
            ["Expected \\ chosen", *router.routes],
            [[e, *(str(router.confusion[e][c]) for c in router.routes)] for e in router.routes],
        )
        if router.wrong:
            out += ["", "Wrong decisions:", ""]
            out += [
                f"- {w.question_id} expected {w.expected}, chose {w.chosen}: "
                f"{w.question} ({w.reason})"
                for w in router.wrong
            ]
    else:
        out.append("Not run.")

    out += ["", "## Unanswerable questions: corpus coverage", ""]
    out += _table(
        [
            "Question",
            "Retrieval insufficient",
            "Papers above threshold",
            "Top re-rank score",
            "Terms searched",
            "Papers mentioning",
        ],
        [
            [
                f"{c.question_id} {c.question}",
                "yes" if c.retrieval_insufficient else "no",
                str(c.passing_papers),
                f"{_fmt(c.top_rerank_score)} (threshold {c.min_score:g})",
                ", ".join(c.terms),
                str(c.papers_mentioning),
            ]
            for c in summary.coverage
        ],
    )
    if summary.known_limitations:
        out += ["", "## Known limitations", ""]
        out += [f"- {item}" for item in summary.known_limitations]
    out += ["", "## Method notes", ""]
    out += [f"- {note}" for note in summary.method_notes]
    if summary.question_notes:
        out += ["", "## Question notes", ""]
        out += [f"- {q.question_id} ({q.question}): {q.note}" for q in summary.question_notes]
    out += ["", "## Judge check", "", _judge_check(summary), ""]
    return "\n".join(out)


def _judge_check(summary: EvalSummary) -> str:
    text = (
        f"{summary.judge_samples} faithfulness verdicts are in judge_samples.csv for labelling "
        "by hand"
    )
    supported, not_supported = summary.judge_samples_supported, summary.judge_samples_not_supported
    if supported is not None and not_supported is not None:
        text += (
            f": {supported} the judge called supported and {not_supported} not supported, "
            "chosen by a hash of each statement's question, pipeline and text, so rescoring "
            "other answers does not reshuffle them"
        )
    text += "; run scripts/judge_agreement.py on the labelled file."
    if not_supported is not None and not_supported < JUDGE_SAMPLE_NOT_SUPPORTED:
        text += f" Only {not_supported} not-supported verdicts exist, so all of them are included."
    return text


def summary_markdown(
    rows: Sequence[EvalRow],
    settings: RunSettings,
    router: Sequence[RouterDecision],
    coverage: Sequence[CoverageEvidence],
    judge_samples: int,
) -> str:
    return render_markdown(build_summary(rows, settings, router, coverage, judge_samples))


PER_QUESTION_COLUMNS = [
    "question_id",
    "type",
    "source",
    "reviewed",
    "pipeline",
    "route",
    "status",
    "abstained",
    *ALL_METRICS,
    "citation_pairs",
    "grade_only_sentences",
    "grades_stated",
    "cites_both_sides",
    "latency_ms",
    "input_tokens",
    "output_tokens",
    "judge_calls",
    "judge_seconds",
    "errors",
]


def per_question_rows(rows: Sequence[EvalRow]) -> list[dict[str, object]]:
    out = []
    for row in rows:
        scores = row.scores
        values = row.metric_values
        record: dict[str, object] = {
            "question_id": row.question.id,
            "type": row.question.type,
            "source": row.question.source,
            "reviewed": row.question.reviewed,
            "pipeline": row.pipeline,
            "route": row.response.route or row.pipeline,
            "status": scores.status if scores else "not scored",
            "abstained": scores.abstained if scores else "",
            "citation_pairs": len(scores.citation_checks) if scores else "",
            "grade_only_sentences": scores.grade_only_sentences if scores else "",
            "grades_stated": len(scores.grade_checks) if scores else "",
            "cites_both_sides": (
                cites_both_sides(row.question, row.response)
                if row.question.type == "contested"
                else ""
            ),
            "latency_ms": round(row.response.timings.total_ms),
            "input_tokens": row.response.usage.input_tokens,
            "output_tokens": row.response.usage.output_tokens,
            "judge_calls": sum(scores.judge_calls.values()) if scores else "",
            "judge_seconds": round(scores.judge_seconds, 1) if scores else "",
            "errors": "; ".join(scores.errors) if scores else "",
        }
        for metric in ALL_METRICS:
            value = values.get(metric)
            record[metric] = "" if value is None else round(value, 4)
        out.append(record)
    return out


JUDGE_SAMPLE_COLUMNS = [
    "sample_id",
    "question_id",
    "pipeline",
    "statement",
    "context",
    "judge_verdict",
    "judge_reason",
    "human_label",
]


def _sample_rank(row: EvalRow, statement: str, salt: str = "choose") -> str:
    text = "\x1f".join((salt, row.question.id, row.pipeline, statement))
    return hashlib.sha256(text.encode()).hexdigest()


def judge_samples(
    rows: Sequence[EvalRow],
    supported: int = JUDGE_SAMPLE_SUPPORTED,
    not_supported: int = JUDGE_SAMPLE_NOT_SUPPORTED,
) -> list[dict[str, object]]:
    """Faithfulness verdicts for labelling by hand, with the context each was judged against:
    the statements with the lowest hashes among those the judge called supported and among those
    it did not. A statement's hash depends only on its own question, pipeline and text, so new or
    rescored answers can add a sample but never reorder the ones already chosen."""
    pool = [(row, verdict) for row in rows if row.scores for verdict in row.scores.statements]
    ranked = sorted(pool, key=lambda item: _sample_rank(item[0], item[1].statement))
    chosen = [item for item in ranked if item[1].verdict == 1][:supported]
    chosen += [item for item in ranked if item[1].verdict != 1][:not_supported]
    # A second hash orders the samples, so the two verdict groups are mixed for the labeller.
    chosen.sort(key=lambda item: _sample_rank(item[0], item[1].statement, "order"))
    return [
        {
            "sample_id": f"s{number:02d}",
            "question_id": row.question.id,
            "pipeline": row.pipeline,
            "statement": verdict.statement,
            "context": "\n\n".join(row.scores.contexts) if row.scores else "",
            "judge_verdict": verdict.verdict,
            "judge_reason": verdict.reason,
            "human_label": "",
        }
        for number, (row, verdict) in enumerate(chosen, start=1)
    ]


def write_csv(path: Path, columns: Sequence[str], records: Sequence[dict[str, object]]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(columns))
        writer.writeheader()
        writer.writerows(records)


def write_report(
    directory: Path,
    rows: Sequence[EvalRow],
    settings: RunSettings,
    router: Sequence[RouterDecision],
    coverage: Sequence[CoverageEvidence],
) -> list[Path]:
    directory.mkdir(parents=True, exist_ok=True)
    samples = judge_samples(rows)
    verdicts = Counter(1 if s["judge_verdict"] == 1 else 0 for s in samples)
    summary = build_summary(rows, settings, router, coverage, len(samples), verdicts)
    markdown = directory / "summary.md"
    markdown.write_text(render_markdown(summary))
    data = directory / "summary.json"
    data.write_text(summary.model_dump_json(indent=2) + "\n")
    per_question = directory / "per_question.csv"
    write_csv(per_question, PER_QUESTION_COLUMNS, per_question_rows(rows))
    samples_path = directory / "judge_samples.csv"
    write_csv(samples_path, JUDGE_SAMPLE_COLUMNS, samples)
    return [markdown, data, per_question, samples_path]


def judge_agreement(records: Sequence[dict[str, str]]) -> dict[str, float | int | None]:
    """Agreement and Cohen's kappa between the judge and the labelled rows (1 or 0)."""
    labelled = [r for r in records if str(r.get("human_label", "")).strip() in ("0", "1")]
    pairs = [(int(r["judge_verdict"]), int(r["human_label"])) for r in labelled]
    if not pairs:
        return {"labelled": 0, "agreement": None, "kappa": None}
    observed = sum(j == h for j, h in pairs) / len(pairs)
    judge_counts = Counter(j for j, _ in pairs)
    human_counts = Counter(h for _, h in pairs)
    expected = sum((judge_counts[v] / len(pairs)) * (human_counts[v] / len(pairs)) for v in (0, 1))
    kappa = None if expected == 1 else (observed - expected) / (1 - expected)
    return {"labelled": len(pairs), "agreement": observed, "kappa": kappa}
