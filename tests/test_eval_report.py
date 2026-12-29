import csv
from pathlib import Path

import pytest

from backend.evaluation.report import (
    JUDGE_SAMPLE_COLUMNS,
    KNOWN_LIMITATIONS,
    PER_QUESTION_COLUMNS,
    RELEVANCY_NOTE,
    CoverageEvidence,
    EvalRow,
    EvalSummary,
    RunSettings,
    abstention_rates,
    build_summary,
    contradiction_recall,
    judge_agreement,
    judge_calls_per_answer,
    judge_samples,
    latency_and_tokens,
    metric_summary,
    render_markdown,
    summary_markdown,
    write_report,
)
from backend.evaluation.router_check import RouterDecision, RouterQuestion
from backend.evaluation.scoring import AnswerScores, StatementVerdict
from scripts import judge_agreement as agreement_script
from tests.eval_fakes import question, response

SETTINGS = RunSettings(
    date="2026-12-24",
    pipelines=["vector", "graph"],
    questions=3,
    unreviewed=3,
    answer_llm="gemini",
    judge="qwen3:8b (Ollama)",
    embeddings="qe@1",
    prompt_versions={"answer": "v1", "graph_answer": "v1", "judge_citation": "v1"},
    retriever_models={"query_encoder": "qe@1", "reranker": "rr@1"},
    graph_fingerprint="fp1",
    papers_extracted=1335,
    ragas_version="0.4.4",
    metrics_version="1",
)
COVERAGE = [
    CoverageEvidence(
        question_id="q36",
        question="Glaucoma?",
        retrieval_insufficient=True,
        passing_papers=1,
        top_rerank_score=2.36,
        min_score=2.0,
        terms=["glaucoma"],
        papers_mentioning=0,
    )
]


def scores(
    faithfulness: float | None = None,
    correctness: float | None = None,
    *,
    abstained: bool = False,
    statements: int = 0,
    calls: int = 10,
) -> AnswerScores:
    return AnswerScores(
        abstained=abstained,
        status="abstained" if abstained else "scored",
        metrics={"faithfulness": faithfulness, "answer_correctness": correctness},
        statements=[
            StatementVerdict(statement=f"Statement {i}.", verdict=i % 2, reason="r")
            for i in range(statements)
        ],
        contexts=["Context one.", "Context two."],
        judge_calls={"faithfulness": 2, "citation_precision": calls - 2},
    )


def rows() -> list[EvalRow]:
    contested = question("q21", "contested", source="graph")
    unanswerable = question("q36", "unanswerable")
    return [
        EvalRow(
            question=question("q01"),
            pipeline="vector",
            response=response(total_ms=1000),
            scores=scores(0.8, 0.6, statements=3),
        ),
        EvalRow(
            question=question("q01"),
            pipeline="graph",
            response=response(pipeline="graph", total_ms=3000),
            scores=scores(1.0, 0.9, statements=4),
        ),
        EvalRow(
            question=contested,
            pipeline="vector",
            response=response(cited=("111",), total_ms=2000),
            scores=scores(0.6, 0.4, statements=2),
        ),
        EvalRow(
            question=contested,
            pipeline="graph",
            response=response(pipeline="graph", total_ms=4000),
            scores=scores(0.9, 0.7),
        ),
        EvalRow(
            question=unanswerable,
            pipeline="vector",
            response=response(insufficient=True, total_ms=500),
            scores=scores(abstained=True, calls=2),
        ),
        EvalRow(
            question=question("q02"),
            pipeline="vector",
            response=response("The sources do not answer this question.", cited=()),
            scores=scores(None, 0.0, abstained=True, calls=2),
        ),
    ]


def decisions() -> list[RouterDecision]:
    def decision(qid: str, expected: str, chosen: str) -> RouterDecision:
        q = RouterQuestion(
            id=qid, question=f"{qid}?", condition="pcos", expected_route=expected, category="c"
        )  # type: ignore[arg-type]
        return RouterDecision(question=q, route=chosen, reason="because", question_type="fact")

    return [decision("h01", "vector", "vector"), decision("h02", "graph", "vector")]


def test_metric_means_count_only_scored_answers() -> None:
    vector = [r for r in rows() if r.pipeline == "vector"]

    assert metric_summary(vector, "faithfulness") == (pytest.approx(0.7), 2)
    # The abstention on q02 counts as 0 for correctness.
    assert metric_summary(vector, "answer_correctness") == (pytest.approx(1.0 / 3), 3)


def test_contradiction_recall_and_abstention_rates() -> None:
    by = {p: [r for r in rows() if r.pipeline == p] for p in ("vector", "graph")}

    assert contradiction_recall(by["vector"]) == (0.0, 1)
    assert contradiction_recall(by["graph"]) == (1.0, 1)
    assert abstention_rates(by["vector"]) == (1.0, pytest.approx(1 / 3))
    assert abstention_rates(by["graph"]) == (None, 0.0)


def test_latency_tokens_and_judge_calls() -> None:
    graph = [r for r in rows() if r.pipeline == "graph"]

    usage = latency_and_tokens(graph)

    assert usage["p50_ms"] == 3500.0
    assert usage["p95_ms"] == pytest.approx(3950.0)
    assert usage["input_tokens"] == 100.0
    assert judge_calls_per_answer(graph) == 10.0


def test_the_summary_has_every_section() -> None:
    text = summary_markdown(rows(), SETTINGS, decisions(), COVERAGE, judge_samples=9)

    for heading in (
        "## Run settings",
        "## By pipeline",
        "## Contradictions, abstention, latency and tokens",
        "## Scored and abstained answers",
        "## By question type",
        "## By question source",
        "## Citation precision exclusions and grade fidelity",
        "## Router accuracy on held-out questions",
        "## Unanswerable questions: corpus coverage",
        "## Judge check",
    ):
        assert heading in text
    assert "- Graph fingerprint: fp1" in text
    assert "- Papers with extracted claims: 1,335" in text
    assert "1 of 2 correct (50%)." in text
    assert "- h02 expected graph, chose vector: h02? (because)" in text
    assert "| q36 Glaucoma? | yes | 1 | 2.36 (threshold 2) | glaucoma | 0 |" in text
    assert "| vector | 3 | 2 | 1 |" in text


def test_judge_samples_are_stratified_by_verdict_and_repeatable() -> None:
    # The fixture's 9 statements: 5 the judge did not support and 4 it supported.
    first = judge_samples(rows(), supported=3, not_supported=2)

    assert first == judge_samples(list(reversed(rows())), supported=3, not_supported=2)
    assert sorted(s["judge_verdict"] for s in first) == [0, 0, 1, 1, 1]
    assert [s["sample_id"] for s in first] == ["s01", "s02", "s03", "s04", "s05"]
    assert all(s["human_label"] == "" for s in first)
    assert first[0]["context"] == "Context one.\n\nContext two."


def test_a_short_verdict_group_is_taken_whole() -> None:
    samples = judge_samples(rows(), supported=15, not_supported=5)

    assert sorted(s["judge_verdict"] for s in samples) == [0] * 5 + [1] * 4


def test_new_statements_never_reorder_the_samples_already_chosen() -> None:
    before = judge_samples(rows(), supported=2, not_supported=2)
    extra = rows()
    extra.append(
        EvalRow(
            question=question("q03"),
            pipeline="graph",
            response=response(pipeline="graph"),
            scores=scores(0.5, 0.5, statements=6),
        )
    )
    after = judge_samples(extra, supported=2, not_supported=2)

    kept = [s["statement"] for s in after if s["question_id"] != "q03"]
    before_statements = [s["statement"] for s in before]
    # Every sample after is either new or one that was chosen before, in the same order.
    assert kept == [s for s in before_statements if s in kept]
    assert len(after) == 4


def test_write_report_writes_four_files(tmp_path: Path) -> None:
    paths = write_report(tmp_path / "out", rows(), SETTINGS, decisions(), COVERAGE)

    assert [p.name for p in paths] == [
        "summary.md",
        "summary.json",
        "per_question.csv",
        "judge_samples.csv",
    ]
    with paths[2].open() as handle:
        per_question = list(csv.DictReader(handle))
    assert list(per_question[0]) == PER_QUESTION_COLUMNS
    assert len(per_question) == 6
    assert per_question[2]["cites_both_sides"] == "False"
    assert per_question[4]["status"] == "abstained"
    with paths[3].open() as handle:
        assert list(csv.DictReader(handle).fieldnames or []) == JUDGE_SAMPLE_COLUMNS


def test_summary_json_holds_the_numbers_the_markdown_shows(tmp_path: Path) -> None:
    paths = write_report(tmp_path / "out", rows(), SETTINGS, decisions(), COVERAGE)

    summary = EvalSummary.model_validate_json(paths[1].read_text())

    assert render_markdown(summary) == paths[0].read_text()
    vector = next(row for row in summary.by_pipeline if row.pipeline == "vector")
    assert vector.metrics["faithfulness"].count > 0
    assert summary.router is not None
    assert summary.settings == SETTINGS


def test_judge_agreement_and_kappa() -> None:
    records = [
        {"judge_verdict": "1", "human_label": "1"},
        {"judge_verdict": "1", "human_label": "1"},
        {"judge_verdict": "0", "human_label": "0"},
        {"judge_verdict": "1", "human_label": "0"},
        {"judge_verdict": "0", "human_label": ""},
    ]

    result = judge_agreement(records)

    assert result["labelled"] == 4
    assert result["agreement"] == 0.75
    assert result["kappa"] == pytest.approx(0.5)
    assert judge_agreement([{"judge_verdict": "1", "human_label": ""}])["agreement"] is None
    assert judge_agreement([{"judge_verdict": "1", "human_label": "1"}])["kappa"] is None


def test_the_agreement_script_reads_a_labelled_file(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    path = tmp_path / "judge_samples.csv"
    path.write_text("sample_id,judge_verdict,human_label\ns01,1,1\ns02,0,1\ns03,1,\n")

    assert agreement_script.main([str(path)]) == 0
    out = capsys.readouterr().out
    assert "Labelled: 2 of 3" in out
    assert "Agreement: 50%" in out


def test_the_summary_counts_exclusions_and_lists_grade_mismatches() -> None:
    from backend.evaluation.metrics import GradeCheck

    graded = scores(0.9, 0.8)
    graded.grade_only_sentences = 2
    graded.grade_checks = [
        GradeCheck(sentence="a", stated="High", finding="Metformin -> Hirsutism", actual="High"),
        GradeCheck(sentence="b", stated="Low", finding="Metformin -> BMI", actual="Moderate"),
        GradeCheck(sentence="c", stated="High", finding=None, actual=None),
    ]
    row = EvalRow(
        question=question("q11"),
        pipeline="graph",
        response=response(pipeline="graph"),
        scores=graded,
    )

    text = summary_markdown([row], SETTINGS, [], [], judge_samples=0)

    assert "| graph | 0 | 2 | 3 | 1 | 1 |" in text
    assert "- q11 graph: stated Low, finding Metformin -> BMI is Moderate" in text


def test_question_notes_are_listed_once() -> None:
    noted = question("q01").model_copy(update={"note": "Kept as a hard retrieval test."})
    rows = [
        EvalRow(question=noted, pipeline=name, response=response(), scores=scores(1.0, 1.0))
        for name in ("vector", "graph")
    ]

    text = summary_markdown(rows, SETTINGS, [], [], judge_samples=0)

    assert text.count("- q01 (") == 1
    assert "## Question notes" in text and "Kept as a hard retrieval test." in text
    assert "## Question notes" not in summary_markdown(
        [
            EvalRow(
                question=question("q02"),
                pipeline="vector",
                response=response(),
                scores=scores(1.0, 1.0),
            )
        ],
        SETTINGS,
        [],
        [],
        judge_samples=0,
    )


def test_the_summary_explains_both_relevancy_scores_and_the_method_notes() -> None:
    text = summary_markdown(rows(), SETTINGS, decisions(), COVERAGE, judge_samples=9)

    assert "Relevancy, no noncommittal penalty" in text and RELEVANCY_NOTE in text
    assert "## Method notes" in text and "only matched concept is the condition itself" in text


def test_the_summary_gives_bootstrap_intervals_and_paired_differences(tmp_path: Path) -> None:
    summary = build_summary(rows(), SETTINGS, decisions(), COVERAGE, 2)
    assert summary.bootstrap is not None
    assert (summary.bootstrap.resamples, summary.bootstrap.questions) == (1000, 4)
    assert [row.pipeline for row in summary.intervals] == ["vector", "graph"]
    vector = summary.intervals[0].metrics
    assert vector["faithfulness"].estimate == pytest.approx(0.7)
    assert vector["faithfulness"].count == 2
    assert vector["contradiction_recall"].count == 1
    [difference] = summary.differences
    assert (difference.pipeline, difference.baseline) == ("graph", "vector")
    # Graph is 0.2 and 0.3 above vector on the two questions both answered.
    faithfulness = difference.metrics["faithfulness"]
    assert faithfulness.count == 2
    assert faithfulness.estimate == pytest.approx(0.25)
    assert faithfulness.low == pytest.approx(0.2)
    assert faithfulness.high == pytest.approx(0.3)
    assert build_summary(rows(), SETTINGS, decisions(), COVERAGE, 2) == summary

    markdown = render_markdown(summary)
    assert "## Confidence intervals" in markdown
    assert "| Faithfulness | 0.70 [0.60, 0.80] (2) | 0.95 [0.90, 1.00] (2) |" in markdown
    assert "graph minus vector" in markdown
    assert "+0.25 [+0.20, +0.30] (2)" in markdown

    write_report(tmp_path, rows(), SETTINGS, decisions(), COVERAGE)
    loaded = EvalSummary.model_validate_json((tmp_path / "summary.json").read_text())
    assert loaded.differences == summary.differences


def test_a_summary_written_before_intervals_still_loads() -> None:
    data = build_summary(rows(), SETTINGS, decisions(), COVERAGE, 2).model_dump()
    for field in ("bootstrap", "interval_metrics", "intervals", "differences"):
        data.pop(field)
    older = EvalSummary.model_validate(data)
    assert older.intervals == []
    assert "## Confidence intervals" not in render_markdown(older)


def test_the_summary_lists_the_known_limitations_before_the_method_notes() -> None:
    summary = build_summary(rows(), SETTINGS, decisions(), COVERAGE, 2)
    markdown = render_markdown(summary)

    assert summary.known_limitations == list(KNOWN_LIMITATIONS)
    assert markdown.index("## Known limitations") < markdown.index("## Method notes")
    assert all(f"- {item}" in markdown for item in KNOWN_LIMITATIONS)
    data = summary.model_dump()
    data.pop("known_limitations")
    assert "## Known limitations" not in render_markdown(EvalSummary.model_validate(data))


def test_the_judge_check_gives_the_split_and_says_when_a_group_runs_short() -> None:
    full = render_markdown(
        build_summary(rows(), SETTINGS, decisions(), COVERAGE, 20, {1: 15, 0: 5})
    )
    short = render_markdown(
        build_summary(rows(), SETTINGS, decisions(), COVERAGE, 18, {1: 15, 0: 3})
    )

    assert "15 the judge called supported and 5 not supported" in full
    assert "Only" not in full.split("## Judge check")[1]
    assert "Only 3 not-supported verdicts exist, so all of them are included." in short


def test_the_two_verdict_groups_are_mixed_in_the_sample_order() -> None:
    many = [
        EvalRow(
            question=question(f"q{i:02d}"),
            pipeline="vector",
            response=response(),
            scores=scores(0.5, 0.5, statements=4),
        )
        for i in range(1, 11)
    ]
    verdicts = [s["judge_verdict"] for s in judge_samples(many, supported=6, not_supported=6)]

    assert sorted(verdicts) == [0] * 6 + [1] * 6
    assert verdicts not in (sorted(verdicts), sorted(verdicts, reverse=True))
