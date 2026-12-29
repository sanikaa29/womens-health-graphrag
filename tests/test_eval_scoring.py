import asyncio
from typing import Any

import pytest
from ragas.metrics.collections.answer_relevancy.util import AnswerRelevanceOutput
from ragas.metrics.collections.faithfulness.util import NLIStatementOutput

from backend.evaluation.judge import JudgeError, OllamaJudge
from backend.evaluation.scoring import RAGAS_METRICS, RELEVANCY_NO_PENALTY, Scorer, failed_metrics
from backend.pipelines.vector_rag import LLM_ABSTENTION
from backend.prompts.loader import load_prompt
from tests.eval_fakes import FakeJudgeClient, finding, question, response

NLI_REPLY = {
    "statements": [
        {"statement": "Metformin helps.", "reason": "stated", "verdict": 1},
        {"statement": "It is safe.", "reason": "not stated", "verdict": 0},
    ]
}


class FakeMetric:
    def __init__(self, judge: OllamaJudge, value: float, nli: bool = False) -> None:
        self.judge = judge
        self.value = value
        self.nli = nli
        self.inputs: list[dict[str, Any]] = []

    async def ascore(self, **kwargs: Any) -> float:
        self.inputs.append(kwargs)
        if self.nli:
            await self.judge.agenerate("verdicts", NLIStatementOutput)
        return self.value


def make_scorer(replies: list[Any] | None = None) -> tuple[Scorer, dict[str, FakeMetric]]:
    judge = OllamaJudge(FakeJudgeClient(replies))
    metrics = {name: FakeMetric(judge, 0.5) for name in RAGAS_METRICS}
    metrics["faithfulness"] = FakeMetric(judge, 0.5, nli=True)
    return Scorer(judge, metrics, load_prompt("judge_citation", "v1")), metrics


def test_an_answer_gets_all_five_metrics_and_citation_precision() -> None:
    scorer, metrics = make_scorer(
        [NLI_REPLY, {"supported": True, "reason": "a"}, {"supported": False, "reason": "b"}]
    )

    scores = scorer.score(question(), response())

    assert scores.status == "scored"
    assert {m: scores.metrics[m] for m in RAGAS_METRICS} == dict.fromkeys(RAGAS_METRICS, 0.5)
    assert scores.metrics["citation_precision"] == 0.5
    assert [(c.pmid, c.supported) for c in scores.citation_checks] == [
        ("111", True),
        ("222", False),
    ]
    assert [s.verdict for s in scores.statements] == [1, 0]
    assert scores.judge_calls == {"faithfulness": 1, "citation_precision": 2}
    assert scores.judge_max_input_tokens == {"faithfulness": 10, "citation_precision": 10}
    # Every judge output is kept for diagnosis, with the paper text each citation was judged on.
    assert [(c.metric, c.output) for c in scores.judge_outputs][1:] == [
        ("citation_precision", {"supported": True, "reason": "a"}),
        ("citation_precision", {"supported": False, "reason": "b"}),
    ]
    assert all(c.paper_text for c in scores.citation_checks)
    # The Ragas metrics see the answer without its citation tags.
    assert metrics["faithfulness"].inputs[0]["response"] == "Metformin helps. It is safe."
    assert set(metrics["context_recall"].inputs[0]) == {
        "user_input",
        "retrieved_contexts",
        "reference",
    }


def test_an_abstention_on_an_answerable_question_scores_zero_correctness_only() -> None:
    scorer, metrics = make_scorer()

    scores = scorer.score(question(), response(LLM_ABSTENTION, cited=()))

    assert scores.abstained and scores.status == "abstained"
    assert scores.metrics == {"answer_correctness": 0.0}
    assert all(not m.inputs for m in metrics.values())
    assert scores.judge_calls == {}


def test_unanswerable_questions_skip_ragas() -> None:
    scorer, metrics = make_scorer()

    abstaining = scorer.score(question(type_="unanswerable"), response(insufficient=True))
    answering = scorer.score(question(type_="unanswerable"), response())

    assert abstaining.metrics == {}
    assert answering.status == "answered an unanswerable question"
    assert answering.metrics == {"citation_precision": 1.0, "grade_fidelity": None}
    assert all(not m.inputs for m in metrics.values())


def test_a_citation_outside_the_context_is_unsupported_without_a_judge_call() -> None:
    scorer, _ = make_scorer([NLI_REPLY])

    scores = scorer.score(question(), response("Metformin helps [PMID:999].", cited=("999",)))

    assert scores.citation_checks[0].supported is False
    assert scores.judge_calls == {"faithfulness": 1}


def test_graph_answers_are_judged_against_finding_contexts() -> None:
    scorer, metrics = make_scorer([NLI_REPLY])

    scorer.score(question(), response(pipeline="graph", findings=[finding()]))

    assert metrics["faithfulness"].inputs[0]["retrieved_contexts"][0].startswith("Finding:")


def test_context_metrics_are_skipped_without_context() -> None:
    scorer, metrics = make_scorer()
    empty = response()
    empty.sources = []

    scores = scorer.score(question(), empty)

    assert scores.metrics["faithfulness"] is None
    assert scores.metrics["context_precision"] is None
    assert scores.metrics["response_relevancy"] == 0.5
    assert not metrics["faithfulness"].inputs


def test_a_failing_metric_is_recorded_and_the_rest_still_run() -> None:
    scorer, metrics = make_scorer([NLI_REPLY])

    async def broken(**kwargs: Any) -> float:
        raise ValueError("no statements")

    metrics["context_recall"].ascore = broken  # type: ignore[method-assign]

    scores = scorer.score(question(), response())

    assert scores.metrics["context_recall"] is None
    assert scores.errors == ["context_recall: no statements"]
    assert scores.metrics["answer_correctness"] == 0.5


def test_nan_scores_become_missing() -> None:
    scorer, metrics = make_scorer([NLI_REPLY])
    metrics["answer_correctness"].value = float("nan")

    assert scorer.score(question(), response()).metrics["answer_correctness"] is None
    assert asyncio.iscoroutinefunction(FakeMetric.ascore)


def test_grade_only_sentences_are_left_out_of_citation_precision() -> None:
    scorer, _ = make_scorer([NLI_REPLY, {"supported": True, "reason": "stated"}])
    answer = (
        "The evidence graph grades this finding High [PMID:111] [PMID:222]. "
        "The evidence graph grades this finding High that metformin helps [PMID:111]."
    )

    scores = scorer.score(question(), response(answer, pipeline="graph", findings=[finding()]))

    assert scores.grade_only_sentences == 1
    assert [(c.sentence, c.pmid) for c in scores.citation_checks] == [("Metformin helps", "111")]
    assert scores.metrics["citation_precision"] == 1.0
    assert scores.metrics["grade_fidelity"] == 1.0
    assert len(scores.grade_checks) == 2


def test_each_citation_is_judged_against_its_own_clause() -> None:
    scorer, _ = make_scorer([NLI_REPLY])
    answer = "Metformin helps [PMID:111], and it is safe [PMID:222]."

    scores = scorer.score(question(), response(answer))

    assert [(c.sentence, c.pmid, c.context) for c in scores.citation_checks] == [
        ("Metformin helps", "111", "Metformin helps, and it is safe."),
        ("And it is safe", "222", "Metformin helps, and it is safe."),
    ]
    assert all(c.paper_text.startswith(f"PMID {c.pmid} (") for c in scores.citation_checks)


class FakeEmbeddings:
    def embed_text(self, text: str) -> list[float]:
        return [1.0, 0.0]

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        return [[1.0, 1.0] for _ in texts]


class RelevancyMetric(FakeMetric):
    """Writes one question from the answer and, like Ragas, scores 0 if it is noncommittal."""

    async def ascore(self, **kwargs: Any) -> float:
        output = await self.judge.agenerate("relevancy", AnswerRelevanceOutput)
        return 0.0 if output.noncommittal else self.value


def test_relevancy_is_also_reported_without_the_noncommittal_penalty() -> None:
    judge = OllamaJudge(
        FakeJudgeClient([NLI_REPLY, {"question": "Does metformin help?", "noncommittal": 1}])
    )
    metrics: dict[str, Any] = {name: FakeMetric(judge, 0.5) for name in RAGAS_METRICS}
    metrics["faithfulness"] = FakeMetric(judge, 0.5, nli=True)
    metrics["response_relevancy"] = RelevancyMetric(judge, 0.9)
    scorer = Scorer(
        judge,
        metrics,
        load_prompt("judge_citation", "v2"),
        embeddings=FakeEmbeddings(),  # type: ignore[arg-type]
    )

    scores = scorer.score(question(), response())

    assert scores.metrics["response_relevancy"] == 0.0
    assert scores.metrics[RELEVANCY_NO_PENALTY] == pytest.approx(2**-0.5)


def test_rescoring_runs_only_the_failed_metrics_and_keeps_the_rest() -> None:
    scorer, metrics = make_scorer([NLI_REPLY])
    real_faithfulness = metrics["faithfulness"].ascore

    async def cut_off(**kwargs: Any) -> float:
        raise JudgeError("judge reply for faithfulness was cut off at 1024 output tokens")

    metrics["faithfulness"].ascore = cut_off  # type: ignore[method-assign]
    metrics["answer_correctness"].value = float("nan")
    first = scorer.score(question(), response())
    assert failed_metrics(first) == ["faithfulness"]
    calls_before = list(first.judge_outputs)

    metrics["faithfulness"].ascore = real_faithfulness  # type: ignore[method-assign]
    for name in RAGAS_METRICS:
        metrics[name].inputs.clear()
    scorer.judge.client.replies = [NLI_REPLY]  # type: ignore[attr-defined]
    rescored = scorer.rescore(question(), response(), first)

    assert rescored.metrics["faithfulness"] == 0.5
    assert [s.statement for s in rescored.statements] == ["Metformin helps.", "It is safe."]
    assert rescored.errors == []
    assert failed_metrics(rescored) == []
    # Every other metric keeps its cached value, and only faithfulness asked the judge again.
    assert {k: v for k, v in rescored.metrics.items() if k != "faithfulness"} == {
        k: v for k, v in first.metrics.items() if k != "faithfulness"
    }
    assert [name for name in RAGAS_METRICS if metrics[name].inputs] == ["faithfulness"]
    assert rescored.judge_outputs[: len(calls_before)] == calls_before
    assert rescored.judge_calls["faithfulness"] == 1
    assert first.metrics["faithfulness"] is None


def test_a_metric_that_does_not_apply_is_not_rescored() -> None:
    scorer, _ = make_scorer()
    empty = response()
    empty.sources = []
    scores = scorer.score(question(), empty)

    assert scores.metrics["context_precision"] is None
    assert failed_metrics(scores) == []
    assert scorer.rescore(question(), empty, scores) is scores
