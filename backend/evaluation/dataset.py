import json
import re
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field, model_validator

DATASETS_DIR = Path(__file__).resolve().parent / "datasets"
EVAL_QUESTIONS = DATASETS_DIR / "eval_questions.jsonl"
ROUTER_HELDOUT = DATASETS_DIR / "router_heldout.jsonl"

QuestionType = Literal["fact", "comparison", "contested", "multi_hop", "unanswerable"]
QUESTION_TYPES: tuple[QuestionType, ...] = (
    "fact",
    "comparison",
    "contested",
    "multi_hop",
    "unanswerable",
)
CITATION = re.compile(r"\[PMID:(\d+)\]")


class ReviewGateError(Exception):
    pass


class Coverage(BaseModel):
    """Search terms showing that the corpus does not cover an unanswerable question."""

    terms: list[str] = Field(min_length=1)
    papers_mentioning: int | None = None


class EvalQuestion(BaseModel):
    id: str
    question: str
    condition: str = "pcos"
    type: QuestionType
    source: Literal["graph", "independent"]
    reference: str
    key_pmids: list[str]
    side_a_pmids: list[str] = Field(default_factory=list)
    side_b_pmids: list[str] = Field(default_factory=list)
    coverage: Coverage | None = None
    note: str | None = None
    reviewed: bool = False

    @property
    def answerable(self) -> bool:
        return self.type != "unanswerable"

    @model_validator(mode="after")
    def _check(self) -> "EvalQuestion":
        cited = set(CITATION.findall(self.reference))
        if self.answerable:
            if not self.key_pmids:
                raise ValueError(f"{self.id}: an answerable question needs key_pmids")
            if cited != set(self.key_pmids):
                raise ValueError(f"{self.id}: the reference must cite exactly the key_pmids")
        elif self.key_pmids or cited:
            raise ValueError(f"{self.id}: an unanswerable question cites no papers")
        elif self.coverage is None:
            raise ValueError(f"{self.id}: an unanswerable question needs coverage terms")
        if self.type == "contested":
            side_a, side_b = set(self.side_a_pmids), set(self.side_b_pmids)
            if not side_a or not side_b:
                raise ValueError(f"{self.id}: a contested question needs both sides")
            if side_a & side_b or not (side_a | side_b) <= set(self.key_pmids):
                raise ValueError(f"{self.id}: sides must be disjoint key_pmids")
        elif self.side_a_pmids or self.side_b_pmids:
            raise ValueError(f"{self.id}: only contested questions have sides")
        return self


def load_eval_questions(path: Path = EVAL_QUESTIONS) -> list[EvalQuestion]:
    questions = [
        EvalQuestion.model_validate(json.loads(line))
        for line in path.read_text().splitlines()
        if line.strip()
    ]
    ids = [q.id for q in questions]
    repeated = sorted({i for i in ids if ids.count(i) > 1})
    if repeated:
        raise ValueError(f"repeated question ids: {', '.join(repeated)}")
    return questions


def check_reviewed(questions: list[EvalQuestion], allow_unreviewed: bool) -> None:
    """The full evaluation runs only on references a person has checked."""
    pending = [q.id for q in questions if not q.reviewed]
    if pending and not allow_unreviewed:
        shown = ", ".join(pending[:10]) + (" ..." if len(pending) > 10 else "")
        raise ReviewGateError(
            f'{len(pending)} questions are not reviewed ({shown}): set "reviewed": true after '
            "checking each reference, or pass --allow-unreviewed for a pilot run"
        )
