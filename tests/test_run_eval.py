import argparse
from pathlib import Path
from typing import Any

import pytest

from backend.evaluation.cache import EvalCache, ScoreKey, reference_digest
from backend.evaluation.dataset import ROUTER_HELDOUT
from backend.evaluation.judge import JudgeUnavailableError, PromptTooLongError
from backend.evaluation.run_eval import (
    GenerationRecord,
    answer_key,
    cached_answers,
    cached_rows,
    coverage_evidence,
    load_generation,
    parse_args,
    pipeline_list,
    route_heldout,
    save_generation,
    score,
    select_questions,
)
from backend.evaluation.scoring import METRICS_VERSION, AnswerScores
from tests.eval_fakes import question, response


class FakeAgent:
    def decide(self, question: str, condition: str) -> dict[str, Any]:
        return {"route": "vector", "reasons": ["first", "last reason"], "question_type": "fact"}


def test_pipeline_list_validates_names() -> None:
    assert pipeline_list("graph, vector,graph") == ["graph", "vector"]
    with pytest.raises(argparse.ArgumentTypeError, match="choose from vector, graph, agent"):
        pipeline_list("vector,sparse")


def test_generate_and_score_only_exclude_each_other() -> None:
    assert parse_args([]).pipelines == ["vector", "graph", "agent"]
    with pytest.raises(SystemExit):
        parse_args(["--only-generate", "--only-score"])


def test_report_only_excludes_the_other_stages() -> None:
    with pytest.raises(SystemExit):
        parse_args(["--report-only", "--only-score"])


def test_report_versions_need_report_only() -> None:
    with pytest.raises(SystemExit):
        parse_args(["--metrics-version", "2"])
    args = parse_args(["--report-only", "--metrics-version", "2", "--date", "2026-12-24"])
    assert (args.metrics_version, args.date) == ("2", "2026-12-24")


def test_questions_can_be_limited_or_picked_by_id() -> None:
    questions = [question("q01"), question("q02"), question("q03")]

    assert [q.id for q in select_questions(questions, 2, None)] == ["q01", "q02"]
    assert [q.id for q in select_questions(questions, None, "q03,q01")] == ["q03", "q01"]
    with pytest.raises(ValueError, match="unknown question ids: q09"):
        select_questions(questions, None, "q09")


def test_router_check_on_the_heldout_set_needs_no_llm() -> None:
    decisions = route_heldout(FakeAgent(), ROUTER_HELDOUT)

    assert len(decisions) == 30
    assert decisions[0].reason == "last reason"
    assert sum(d.correct for d in decisions) == 10  # the ten vector questions


def test_coverage_evidence_is_given_once_per_unanswerable_question() -> None:
    unanswerable = question("q36", "unanswerable")
    abstaining = response(insufficient=True)
    answers = [
        (question("q01"), "vector", response()),
        (unanswerable, "vector", abstaining),
        (unanswerable, "graph", abstaining),
    ]
    searched: list[list[str]] = []

    def count(terms: list[str]) -> int:
        searched.append(list(terms))
        return 0

    evidence = coverage_evidence(answers, count, min_score=2.0)

    assert len(evidence) == 1
    assert evidence[0].question_id == "q36"
    assert evidence[0].retrieval_insufficient
    assert evidence[0].passing_papers == 2
    assert evidence[0].top_rerank_score == 9.0
    assert evidence[0].papers_mentioning == 0
    assert searched == [["glaucoma"]]


def record(router: list[Any] | None = None) -> GenerationRecord:
    return GenerationRecord(
        answer_llm="gemini-test",
        prompt_versions={"answer": "v1", "graph_answer": "v1"},
        retriever_models={"query_encoder": "q@abc", "reranker": "r@def"},
        graph_fingerprint="fp",
        config_hashes={"agent": "a", "question_matching": "m"},
        min_score=2.0,
        papers_extracted=12,
        router=router or [],
    )


def test_the_scoring_stage_reads_what_the_generation_stage_saved(tmp_path: Path) -> None:
    saved = record(route_heldout(FakeAgent(), ROUTER_HELDOUT)[:2])

    save_generation(saved, tmp_path / "run")
    loaded = load_generation(tmp_path / "run")

    assert loaded == saved
    assert loaded.key(question("q01"), "graph") == answer_key(
        question("q01"),
        "graph",
        llm="gemini-test",
        prompt_versions=saved.prompt_versions,
        retriever_models=saved.retriever_models,
        graph_fingerprint="fp",
        config_hashes=saved.config_hashes,
    )


def test_scoring_without_a_generation_record_stops_with_a_hint(tmp_path: Path) -> None:
    with pytest.raises(SystemExit, match="run with --only-generate and the same --out first"):
        load_generation(tmp_path)


def test_cached_answers_skip_answers_that_were_never_generated(tmp_path: Path) -> None:
    cache = EvalCache(tmp_path)
    saved = record()
    cache.put_answer(saved.key(question("q01"), "vector"), response())

    answers = cached_answers([question("q01")], ["vector", "graph"], saved.key, cache)

    assert [(q.id, name) for q, name, _ in answers] == [("q01", "vector")]


class TooLongScorer:
    def score(self, question: Any, response: Any) -> Any:
        raise PromptTooLongError("faithfulness", 6146, 12288, "was truncated by Ollama")


def test_a_truncated_judge_prompt_stops_scoring_and_names_the_answer(tmp_path: Path) -> None:
    saved = record()
    answers = [(question("q11"), "graph", response())]

    with pytest.raises(SystemExit, match="stopped scoring q11 on graph: the faithfulness judge"):
        score(answers, TooLongScorer(), saved.key, EvalCache(tmp_path), judge="j", embeddings="e")  # type: ignore[arg-type]

    assert list(tmp_path.glob("scores/*.json")) == []


class DownScorer:
    def score(self, question: Any, response: Any) -> Any:
        raise JudgeUnavailableError("the judge is unavailable during faithfulness")


def test_an_unreachable_judge_stops_scoring_without_caching(tmp_path: Path) -> None:
    answers = [(question("q11"), "vector", response())]

    with pytest.raises(SystemExit, match="stopped scoring q11 on vector: the judge is unavailable"):
        score(answers, DownScorer(), record().key, EvalCache(tmp_path), judge="j", embeddings="e")  # type: ignore[arg-type]

    assert list(tmp_path.glob("scores/*.json")) == []


class CountingScorer:
    """Scores every answer, or is interrupted on the answer named in stop_at."""

    def __init__(self, stop_at: str | None = None) -> None:
        self.scored: list[str] = []
        self.stop_at = stop_at

    def score(self, question: Any, response: Any) -> AnswerScores:
        if question.id == self.stop_at:
            raise KeyboardInterrupt
        self.scored.append(question.id)
        return AnswerScores(abstained=False, status="answered", metrics={"faithfulness": 1.0})


def test_a_rerun_after_an_interruption_scores_only_what_is_left(tmp_path: Path) -> None:
    cache, keys = EvalCache(tmp_path), record().key
    answers = [(question(i), "vector", response()) for i in ("q01", "q02", "q03")]

    interrupted = CountingScorer(stop_at="q02")
    with pytest.raises(KeyboardInterrupt):
        score(answers, interrupted, keys, cache, judge="j", embeddings="e")  # type: ignore[arg-type]
    resumed = CountingScorer()
    rows = score(answers, resumed, keys, cache, judge="j", embeddings="e")  # type: ignore[arg-type]
    again = CountingScorer()
    score(answers, again, keys, cache, judge="j", embeddings="e")  # type: ignore[arg-type]

    assert interrupted.scored == ["q01"]
    assert resumed.scored == ["q02", "q03"]
    assert again.scored == []
    assert [row.scores.metrics["faithfulness"] for row in rows] == [1.0, 1.0, 1.0]


def test_report_rows_come_from_cached_scores_of_the_named_version(tmp_path: Path) -> None:
    cache, keys = EvalCache(tmp_path), record().key
    answers = [(question(i), "vector", response()) for i in ("q01", "q02")]
    score(answers, CountingScorer(), keys, cache, judge="j", embeddings="e")  # type: ignore[arg-type]

    rows = cached_rows(
        answers, keys, cache, judge="j", embeddings="e", metrics_version=METRICS_VERSION
    )

    assert [row.question.id for row in rows] == ["q01", "q02"]
    assert [row.scores.metrics["faithfulness"] for row in rows] == [1.0, 1.0]
    with pytest.raises(SystemExit, match="metrics version 2: q01 on vector, q02 on vector"):
        cached_rows(answers, keys, cache, judge="j", embeddings="e", metrics_version="2")


class RescoringScorer(CountingScorer):
    def __init__(self) -> None:
        super().__init__()
        self.rescored: list[str] = []

    def rescore(self, question: Any, response: Any, scores: AnswerScores) -> AnswerScores:
        self.rescored.append(question.id)
        return scores.model_copy(update={"metrics": {"faithfulness": 0.9}, "errors": []})


def test_rescore_failed_fills_only_cached_metrics_the_judge_failed_on(tmp_path: Path) -> None:
    cache, keys = EvalCache(tmp_path), record().key
    answers = [(question(i), "vector", response()) for i in ("q01", "q02")]
    score(answers, CountingScorer(), keys, cache, judge="j", embeddings="e")  # type: ignore[arg-type]
    failed = AnswerScores(
        abstained=False,
        status="scored",
        metrics={"faithfulness": None},
        errors=["faithfulness: judge reply for faithfulness was cut off at 1024 output tokens"],
    )
    key = ScoreKey(
        answer=keys(question("q02"), "vector").digest(),
        judge="j",
        embeddings="e",
        metrics_version=METRICS_VERSION,
        reference=reference_digest(question("q02")),
    )
    cache.put_scores(key, failed.model_dump())

    plain = RescoringScorer()
    score(answers, plain, keys, cache, judge="j", embeddings="e")  # type: ignore[arg-type]
    rescoring = RescoringScorer()
    rows = score(answers, rescoring, keys, cache, judge="j", embeddings="e", rescore_failed=True)  # type: ignore[arg-type]

    assert (plain.scored, plain.rescored) == ([], [])
    assert (rescoring.scored, rescoring.rescored) == ([], ["q02"])
    assert [r.scores.metrics["faithfulness"] for r in rows] == [1.0, 0.9]
    assert AnswerScores.model_validate(cache.get_scores(key)).metrics["faithfulness"] == 0.9


def test_rescore_failed_needs_only_score() -> None:
    with pytest.raises(SystemExit):
        parse_args(["--rescore-failed"])
    assert parse_args(["--only-score", "--rescore-failed"]).rescore_failed
