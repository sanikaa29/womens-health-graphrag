import json
from collections import Counter
from collections.abc import Sequence
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, model_validator

from backend.evaluation.router_check import DATASETS_DIR, RouterDecision

DEV_QUESTIONS = DATASETS_DIR / "dev_questions.jsonl"
DEV_ROUTER = DATASETS_DIR / "dev_router.jsonl"
RETRIEVAL_K = 8


class DevQuestion(BaseModel):
    """A development question built from graph findings: the findings' papers are the relevant
    papers, and for a contested question the papers reporting an effect and those reporting
    none are its two sides. No reference answer."""

    id: str
    question: str
    condition: str
    type: Literal["fact", "comparison", "contested", "multi_hop"]
    finding_ids: list[str]
    relevant_pmids: list[str]
    sides: tuple[list[str], list[str]] | None = None

    @model_validator(mode="after")
    def _check(self) -> "DevQuestion":
        if not self.finding_ids or not self.relevant_pmids:
            raise ValueError(f"{self.id}: needs findings and relevant papers")
        if (self.type == "contested") != (self.sides is not None):
            raise ValueError(f"{self.id}: contested questions, and only they, have sides")
        if self.sides and not (self.sides[0] and self.sides[1]):
            raise ValueError(f"{self.id}: both sides need papers")
        return self


def load_dev_questions(path: Path = DEV_QUESTIONS) -> list[DevQuestion]:
    questions = [
        DevQuestion.model_validate(json.loads(line))
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    repeated = sorted(i for i, n in Counter(q.id for q in questions).items() if n > 1)
    if repeated:
        raise ValueError(f"{path}: repeated ids {', '.join(repeated)}")
    return questions


def recall_at_k(relevant: Sequence[str], ranked: Sequence[str], k: int = RETRIEVAL_K) -> float:
    """Relevant papers in the top k, out of as many as could fit there."""
    wanted = set(relevant)
    return len(wanted & set(ranked[:k])) / min(len(wanted), k)


def reciprocal_rank(relevant: Sequence[str], ranked: Sequence[str], k: int = RETRIEVAL_K) -> float:
    wanted = set(relevant)
    for rank, pmid in enumerate(ranked[:k], start=1):
        if pmid in wanted:
            return 1 / rank
    return 0.0


def cites_both_sides(cited: Sequence[str], sides: tuple[list[str], list[str]]) -> bool:
    found = set(cited)
    return bool(found & set(sides[0])) and bool(found & set(sides[1]))


class RetrievalRow(BaseModel):
    question_id: str
    recall: float
    reciprocal_rank: float
    retrieved: list[str]


class AnswerRow(BaseModel):
    question_id: str
    type: str
    route: str | None
    abstained: bool
    cited: list[str]
    both_sides: bool | None
    citation_warnings: int


class DevReport(BaseModel):
    label: str
    flags: dict[str, object]
    router_correct: int
    router_total: int
    router_wrong: list[str]
    retrieval: list[RetrievalRow]
    answers: list[AnswerRow] = []

    @property
    def recall(self) -> float:
        return sum(r.recall for r in self.retrieval) / len(self.retrieval)

    @property
    def mrr(self) -> float:
        return sum(r.reciprocal_rank for r in self.retrieval) / len(self.retrieval)


def router_summary(decisions: Sequence[RouterDecision]) -> tuple[int, int, list[str]]:
    wrong = [
        f"{d.question.id} expected {d.question.expected_route}, chose {d.route}"
        for d in decisions
        if not d.correct
    ]
    return sum(d.correct for d in decisions), len(decisions), wrong


def format_dev_report(report: DevReport) -> str:
    flags = ", ".join(f"{k}={v}" for k, v in report.flags.items()) or "none"
    lines = [
        f"# Dev report: {report.label}",
        "",
        f"Flags: {flags}",
        "",
        f"Router (dev, {report.router_total} questions): {report.router_correct} correct",
        *(f"- {w}" for w in report.router_wrong),
        "",
        f"Retrieval ({len(report.retrieval)} questions): recall@{RETRIEVAL_K} "
        f"{report.recall:.3f}, MRR {report.mrr:.3f}",
    ]
    if report.answers:
        answers = report.answers
        abstained = [a.question_id for a in answers if a.abstained]
        contested = [a for a in answers if a.both_sides is not None]
        both = sum(bool(a.both_sides) for a in contested)
        routes = Counter(a.route or "-" for a in answers)
        lines += [
            "",
            f"Answers ({len(answers)}): abstained {len(abstained)}"
            + (f" ({', '.join(abstained)})" if abstained else ""),
            f"Both sides cited: {both} of {len(contested)} contested",
            "Routes: " + ", ".join(f"{r} {n}" for r, n in sorted(routes.items())),
            f"Citations per answer: {sum(len(a.cited) for a in answers) / len(answers):.2f}",
            f"Citation verifier warnings: {sum(a.citation_warnings for a in answers)}",
            "",
            "| id | type | route | abstained | cited | both sides | verifier |",
            "|---|---|---|---|---|---|---|",
            *(
                f"| {a.question_id} | {a.type} | {a.route or '-'} | {a.abstained} | "
                f"{len(a.cited)} | {'' if a.both_sides is None else a.both_sides} | "
                f"{a.citation_warnings} |"
                for a in answers
            ),
        ]
    return "\n".join(lines) + "\n"
