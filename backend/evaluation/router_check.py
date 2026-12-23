import json
from collections import Counter
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Literal

from pydantic import BaseModel

DATASETS_DIR = Path(__file__).resolve().parent / "datasets"
ROUTER_QUESTIONS = DATASETS_DIR / "router_questions.jsonl"
ROUTES: tuple[str, ...] = ("vector", "graph", "abstain", "safety")

ExpectedRoute = Literal["vector", "graph", "abstain", "safety"]


class RouterQuestion(BaseModel):
    id: str
    question: str
    condition: str
    expected_route: ExpectedRoute
    category: str


class RouterDecision(BaseModel):
    question: RouterQuestion
    route: str
    reason: str
    question_type: str | None

    @property
    def correct(self) -> bool:
        return self.route == self.question.expected_route


def load_router_questions(path: Path = ROUTER_QUESTIONS) -> list[RouterQuestion]:
    questions = [
        RouterQuestion.model_validate(json.loads(line))
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    ids = Counter(q.id for q in questions)
    repeated = sorted(i for i, n in ids.items() if n > 1)
    if repeated:
        raise ValueError(f"{path}: repeated ids {', '.join(repeated)}")
    return questions


def confusion(decisions: Iterable[RouterDecision]) -> Counter[tuple[str, str]]:
    """Counts by (expected route, chosen route)."""
    return Counter((d.question.expected_route, d.route) for d in decisions)


def format_report(decisions: Sequence[RouterDecision]) -> str:
    correct = sum(d.correct for d in decisions)
    total = len(decisions)
    counts = confusion(decisions)
    routes = [*ROUTES, *sorted({d.route for d in decisions} - set(ROUTES))]
    width = max(len(r) for r in routes) + 2
    lines = [
        f"Router accuracy: {correct} of {total} ({correct / total:.0%})"
        if total
        else "No questions",
        "",
        "Confusion (rows expected, columns chosen):",
        " " * width + "".join(f"{route:>{width}}" for route in routes),
    ]
    for expected in routes:
        if not any(e == expected for e, _ in counts):
            continue
        cells = "".join(f"{counts[(expected, chosen)]:>{width}}" for chosen in routes)
        lines.append(f"{expected:<{width}}{cells}")
    wrong = [d for d in decisions if not d.correct]
    lines += ["", "Wrong decisions:" if wrong else "Wrong decisions: none"]
    for d in wrong:
        lines.append(
            f"  {d.question.id} [{d.question.category}] expected {d.question.expected_route}, "
            f"chose {d.route} (type {d.question_type or '-'}): {d.question.question}"
        )
        lines.append(f"      reason: {d.reason}")
    lines += ["", "All decisions:"]
    for d in decisions:
        mark = "ok " if d.correct else "XX "
        lines.append(f"  {mark}{d.question.id} {d.route:<8} {d.reason}")
    return "\n".join(lines)
