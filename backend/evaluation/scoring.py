import asyncio
import math
import time
from collections.abc import Callable, Mapping, Sequence
from typing import Any, Protocol

import numpy as np
from pydantic import BaseModel, Field
from ragas.embeddings.base import BaseRagasEmbedding

from backend.evaluation.dataset import EvalQuestion
from backend.evaluation.judge import JudgeCall, JudgeError, OllamaJudge
from backend.evaluation.metrics import (
    GradeCheck,
    abstained,
    cited_clauses,
    contexts,
    grade_checks,
    grade_only,
    paper_text,
    strip_citations,
    without_grade,
)
from backend.pipelines.schemas import QueryResponse
from backend.prompts.loader import Prompt

# Raise when the scoring rules or the metric set change, so cached scores are not reused.
METRICS_VERSION = "4"
RAGAS_METRICS = (
    "faithfulness",
    "context_precision",
    "context_recall",
    "response_relevancy",
    "answer_correctness",
)
CITATION_METRIC = "citation_precision"
GRADE_METRIC = "grade_fidelity"
# Response relevancy without Ragas's rule that a noncommittal answer scores 0.
RELEVANCY_NO_PENALTY = "relevancy_no_penalty"
# The Ragas inputs each metric's ascore takes.
METRIC_INPUTS: dict[str, tuple[str, ...]] = {
    "faithfulness": ("user_input", "response", "retrieved_contexts"),
    "context_precision": ("user_input", "reference", "retrieved_contexts"),
    "context_recall": ("user_input", "retrieved_contexts", "reference"),
    "response_relevancy": ("user_input", "response"),
    "answer_correctness": ("user_input", "response", "reference"),
}
CONTEXT_METRICS = {"faithfulness", "context_precision", "context_recall"}


class RagasMetric(Protocol):
    async def ascore(self, **kwargs: Any) -> Any: ...


class StatementVerdict(BaseModel):
    statement: str
    verdict: int
    reason: str


class CitationCheck(BaseModel):
    sentence: str
    pmid: str
    context: str = ""
    supported: bool
    reason: str
    paper_text: str = ""


class AnswerScores(BaseModel):
    abstained: bool
    status: str
    metrics: dict[str, float | None] = Field(default_factory=dict)
    citation_checks: list[CitationCheck] = Field(default_factory=list)
    # Sentences left out of citation precision because they only state a graph grade.
    grade_only_sentences: int = 0
    grade_checks: list[GradeCheck] = Field(default_factory=list)
    statements: list[StatementVerdict] = Field(default_factory=list)
    contexts: list[str] = Field(default_factory=list)
    judge_calls: dict[str, int] = Field(default_factory=dict)
    judge_max_input_tokens: dict[str, int] = Field(default_factory=dict)
    judge_outputs: list[JudgeCall] = Field(default_factory=list)
    judge_seconds: float = 0.0
    errors: list[str] = Field(default_factory=list)


def _error_metric(error: str) -> str:
    return error.split(":", 1)[0]


def failed_metrics(scores: AnswerScores) -> list[str]:
    """Ragas metrics left without a value because the judge failed on them; a metric that does
    not apply, such as a context metric without context, records no error."""
    failed = {_error_metric(e) for e in scores.errors}
    return [n for n in RAGAS_METRICS if n in failed and scores.metrics.get(n) is None]


def _count_calls(scores: AnswerScores) -> None:
    scores.judge_calls = {}
    scores.judge_max_input_tokens = {}
    for call in scores.judge_outputs:
        scores.judge_calls[call.metric] = scores.judge_calls.get(call.metric, 0) + 1
        scores.judge_max_input_tokens[call.metric] = max(
            scores.judge_max_input_tokens.get(call.metric, 0), call.input_tokens
        )


def _value(result: Any) -> float | None:
    value = float(getattr(result, "value", result))
    return None if math.isnan(value) else value


class Scorer:
    """Scores one answer: the five Ragas metrics, then citation precision.

    Abstentions are not scored by the Ragas metrics, except that an abstention on an
    answerable question counts as 0 for answer correctness. Unanswerable questions have no
    reference, so only their citations are checked."""

    def __init__(
        self,
        judge: OllamaJudge,
        metrics: Mapping[str, RagasMetric],
        citation_prompt: Prompt,
        clock: Callable[[], float] = time.perf_counter,
        embeddings: BaseRagasEmbedding | None = None,
    ) -> None:
        self.judge = judge
        self.embeddings = embeddings
        self.metrics = metrics
        self.citation_prompt = citation_prompt
        self._clock = clock

    def score(self, question: EvalQuestion, response: QueryResponse) -> AnswerScores:
        started = self._clock()
        first_call = len(self.judge.calls)
        context = contexts(response)
        scores = AnswerScores(abstained=abstained(response), status="scored", contexts=context)
        if scores.abstained:
            scores.status = "abstained"
            if question.answerable:
                scores.metrics["answer_correctness"] = 0.0
        elif question.answerable:
            self._ragas(question, response, context, scores)
        else:
            scores.status = "answered an unanswerable question"
        if not scores.abstained:
            self._citations(response, scores)
            self._grades(response, scores)
        scores.judge_outputs = list(self.judge.calls[first_call:])
        _count_calls(scores)
        scores.judge_seconds = self._clock() - started
        return scores

    def rescore(
        self, question: EvalQuestion, response: QueryResponse, scores: AnswerScores
    ) -> AnswerScores:
        """Scores again only the Ragas metrics the judge failed on, keeping every other value
        and judge call of the cached scores."""
        names = failed_metrics(scores)
        if not names:
            return scores
        started = self._clock()
        first_call = len(self.judge.calls)
        updated = scores.model_copy(deep=True)
        updated.errors = [e for e in updated.errors if _error_metric(e) not in names]
        self._ragas(question, response, updated.contexts, updated, names)
        updated.judge_outputs += self.judge.calls[first_call:]
        _count_calls(updated)
        updated.judge_seconds += self._clock() - started
        return updated

    def _ragas(
        self,
        question: EvalQuestion,
        response: QueryResponse,
        context: list[str],
        scores: AnswerScores,
        names: Sequence[str] = RAGAS_METRICS,
    ) -> None:
        inputs = {
            "user_input": question.question,
            "response": strip_citations(response.answer),
            "reference": question.reference,
            "retrieved_contexts": context,
        }
        for name in names:
            if name not in self.metrics:
                continue
            if name in CONTEXT_METRICS and not context:
                scores.metrics[name] = None
                continue
            self.judge.metric = name
            first_call = len(self.judge.calls)
            try:
                result = asyncio.run(
                    self.metrics[name].ascore(**{key: inputs[key] for key in METRIC_INPUTS[name]})
                )
            except (JudgeError, ValueError) as error:
                scores.metrics[name] = None
                scores.errors.append(f"{name}: {error}")
                continue
            scores.metrics[name] = _value(result)
            if name == "response_relevancy" and self.embeddings is not None:
                generated = [
                    call.output["question"]
                    for call in self.judge.calls[first_call:]
                    if call.output.get("question")
                ]
                scores.metrics[RELEVANCY_NO_PENALTY] = self._similarity(
                    question.question, generated
                )
            if name == "faithfulness":
                for call in self.judge.calls[first_call:]:
                    if call.output_type == "NLIStatementOutput":
                        scores.statements += [
                            StatementVerdict.model_validate(item)
                            for item in call.output.get("statements", [])
                        ]

    def _similarity(self, question: str, generated: Sequence[str]) -> float:
        """Ragas's relevancy score before its noncommittal rule: the mean cosine similarity of
        the question with the questions the judge wrote from the answer."""
        if not generated or self.embeddings is None:
            return 0.0
        asked = np.asarray(self.embeddings.embed_text(question))
        written = np.asarray(self.embeddings.embed_texts(list(generated)))
        norms = np.linalg.norm(written, axis=1) * np.linalg.norm(asked)
        return float(np.mean(written @ asked / norms))

    def _citations(self, response: QueryResponse, scores: AnswerScores) -> None:
        self.judge.metric = CITATION_METRIC
        for clause in cited_clauses(response.answer):
            if grade_only(clause.text):
                scores.grade_only_sentences += 1
                continue
            claim = without_grade(clause.text)
            for pmid in clause.pmids:
                text = paper_text(response, pmid)
                if not text:
                    scores.citation_checks.append(
                        CitationCheck(
                            sentence=claim,
                            pmid=pmid,
                            context=clause.sentence,
                            supported=False,
                            reason="the paper is not in the answer's context",
                        )
                    )
                    continue
                try:
                    verdict = self.judge.judge_citation(
                        self.citation_prompt, claim, text, sentence=clause.sentence
                    )
                except JudgeError as error:
                    scores.errors.append(f"{CITATION_METRIC}: {error}")
                    continue
                scores.citation_checks.append(
                    CitationCheck(
                        sentence=claim,
                        pmid=pmid,
                        context=clause.sentence,
                        supported=verdict.supported,
                        reason=verdict.reason,
                        paper_text=text,
                    )
                )
        checks = scores.citation_checks
        scores.metrics[CITATION_METRIC] = (
            sum(c.supported for c in checks) / len(checks) if checks else None
        )

    @staticmethod
    def _grades(response: QueryResponse, scores: AnswerScores) -> None:
        """Deterministic: every stated grade against the grade of the finding it refers to."""
        scores.grade_checks = grade_checks(response)
        resolved = [c for c in scores.grade_checks if c.resolved]
        scores.metrics[GRADE_METRIC] = (
            sum(c.matched for c in resolved) / len(resolved) if resolved else None
        )
