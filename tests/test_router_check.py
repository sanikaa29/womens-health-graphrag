from pathlib import Path
from typing import Any

import pytest

from backend.config import Settings
from backend.evaluation.router_check import (
    RouterDecision,
    RouterQuestion,
    confusion,
    format_report,
    load_router_questions,
)
from scripts import router_check


def question(qid: str, expected: str, category: str = "c") -> RouterQuestion:
    return RouterQuestion(
        id=qid,
        question=f"Question {qid}?",
        condition="pcos",
        expected_route=expected,  # type: ignore[arg-type]
        category=category,
    )


def decision(qid: str, expected: str, chosen: str, reason: str = "r") -> RouterDecision:
    return RouterDecision(
        question=question(qid, expected), route=chosen, reason=reason, question_type="fact"
    )


def test_the_shipped_dataset_has_twenty_labelled_questions() -> None:
    questions = load_router_questions()
    routes = [q.expected_route for q in questions]

    assert len(questions) == 20
    assert routes.count("abstain") == 3
    assert routes.count("safety") == 2
    assert routes.count("graph") >= 6 and routes.count("vector") >= 6
    assert {q.condition for q in questions} == {"pcos"}


def test_repeated_ids_are_rejected(tmp_path: Path) -> None:
    line = question("q1", "vector").model_dump_json()
    path = tmp_path / "q.jsonl"
    path.write_text(f"{line}\n{line}\n", encoding="utf-8")

    with pytest.raises(ValueError, match="repeated ids q1"):
        load_router_questions(path)


def test_report_shows_accuracy_confusion_and_wrong_decisions() -> None:
    decisions = [
        decision("a", "vector", "vector"),
        decision("b", "graph", "graph"),
        decision("c", "vector", "graph", "finding X -> Y: 2 papers, High"),
    ]

    assert confusion(decisions)[("vector", "graph")] == 1
    report = format_report(decisions)
    assert report.startswith("Router accuracy: 2 of 3 (67%)")
    assert "vector           1        1        0        0" in report
    assert "graph            0        1        0        0" in report
    assert "  c [c] expected vector, chose graph (type fact): Question c?" in report
    assert "      reason: finding X -> Y: 2 papers, High" in report
    assert "  XX c graph" in report and "  ok a vector" in report


class FakeAgent:
    def __init__(self, routes: dict[str, str]) -> None:
        self.routes = routes
        self.asked: list[str] = []

    def decide(self, question: str, condition: str) -> dict[str, Any]:
        self.asked.append(question)
        route = self.routes[question]
        return {"route": route, "reasons": [f"because {route}"], "question_type": "fact"}


def test_main_decides_every_question_without_answering(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    path = tmp_path / "q.jsonl"
    path.write_text(
        question("q1", "vector").model_dump_json()
        + "\n"
        + question("q2", "graph").model_dump_json()
        + "\n",
        encoding="utf-8",
    )
    agent = FakeAgent({"Question q1?": "vector", "Question q2?": "vector"})
    monkeypatch.setattr(router_check, "get_settings", lambda: Settings(_env_file=None))
    monkeypatch.setattr(router_check, "make_agent", lambda settings: agent)

    assert router_check.main(["--dataset", str(path)]) == 0

    out = capsys.readouterr().out
    assert agent.asked == ["Question q1?", "Question q2?"]
    assert out.startswith("Router accuracy: 1 of 2 (50%)")
    assert "reason: because vector" in out
