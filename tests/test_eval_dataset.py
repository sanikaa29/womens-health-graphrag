import json
from collections import Counter
from pathlib import Path
from typing import Any

import pytest

from backend.evaluation.dataset import (
    ROUTER_HELDOUT,
    ReviewGateError,
    check_reviewed,
    load_eval_questions,
)
from backend.evaluation.router_check import load_router_questions
from tests.eval_fakes import question


def write(path: Path, rows: list[dict[str, Any]]) -> Path:
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    return path


def test_the_eval_set_has_the_planned_mix() -> None:
    questions = load_eval_questions()

    assert len(questions) == 40
    assert Counter(q.type for q in questions) == {
        "fact": 10,
        "comparison": 10,
        "contested": 10,
        "multi_hop": 5,
        "unanswerable": 5,
    }
    contested = [q for q in questions if q.type == "contested"]
    assert Counter(q.source for q in contested) == {"graph": 5, "independent": 5}
    assert any("32920843" in q.key_pmids for q in questions)
    assert any("hirsutism" in q.question and "oral contraceptives" in q.question for q in questions)


def test_the_router_heldout_set_does_not_repeat_the_tuning_set() -> None:
    heldout = load_router_questions(ROUTER_HELDOUT)
    tuning = {q.question.lower() for q in load_router_questions()}

    assert len(heldout) == 30
    assert not {q.question.lower() for q in heldout} & tuning


def test_a_reference_must_cite_exactly_its_key_pmids() -> None:
    with pytest.raises(ValueError, match="exactly the key_pmids"):
        question(key_pmids=["111"])


def test_contested_questions_need_disjoint_sides_from_the_key_pmids() -> None:
    with pytest.raises(ValueError, match="both sides"):
        question(type_="contested", side_b_pmids=[])
    with pytest.raises(ValueError, match="disjoint"):
        question(type_="contested", side_a_pmids=["111"], side_b_pmids=["111"])
    with pytest.raises(ValueError, match="disjoint"):
        question(type_="contested", side_a_pmids=["999"])
    with pytest.raises(ValueError, match="only contested"):
        question(side_a_pmids=["111"])


def test_unanswerable_questions_cite_nothing_and_name_coverage_terms() -> None:
    assert not question(type_="unanswerable").answerable
    with pytest.raises(ValueError, match="cites no papers"):
        question(type_="unanswerable", key_pmids=["111"])
    with pytest.raises(ValueError, match="coverage"):
        question(type_="unanswerable", coverage=None)


def test_repeated_ids_are_rejected(tmp_path: Path) -> None:
    row = question().model_dump()
    with pytest.raises(ValueError, match="repeated question ids: q01"):
        load_eval_questions(write(tmp_path / "q.jsonl", [row, row]))


def test_the_review_gate_blocks_unreviewed_questions() -> None:
    questions = [question("q01", reviewed=True), question("q02"), question("q03")]

    with pytest.raises(ReviewGateError, match=r"2 questions are not reviewed \(q02, q03\)"):
        check_reviewed(questions, allow_unreviewed=False)
    check_reviewed(questions, allow_unreviewed=True)
    check_reviewed(questions[:1], allow_unreviewed=False)
