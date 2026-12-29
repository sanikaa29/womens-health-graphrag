import json
from pathlib import Path

import pytest

from backend.evaluation.dev import (
    DEV_QUESTIONS,
    DEV_ROUTER,
    AnswerRow,
    DevQuestion,
    DevReport,
    RetrievalRow,
    cites_both_sides,
    format_dev_report,
    load_dev_questions,
    recall_at_k,
    reciprocal_rank,
)
from backend.evaluation.router_check import load_router_questions

DATASETS = DEV_QUESTIONS.parent


def question(**changes: object) -> dict[str, object]:
    base: dict[str, object] = {
        "id": "d1",
        "question": "Q?",
        "condition": "pcos",
        "type": "fact",
        "finding_ids": ["f1"],
        "relevant_pmids": ["1", "2"],
    }
    return base | changes


def test_recall_counts_relevant_papers_out_of_what_fits_in_the_top_k() -> None:
    assert recall_at_k(["1", "2"], ["9", "1", "8"]) == 0.5
    many = [str(n) for n in range(20)]
    assert recall_at_k(many, many[:8]) == 1.0
    assert recall_at_k(["1"], ["2"] * 8 + ["1"]) == 0.0


def test_reciprocal_rank_is_one_over_the_first_relevant_rank() -> None:
    assert reciprocal_rank(["5"], ["1", "5"]) == 0.5
    assert reciprocal_rank(["5"], ["1", "2"]) == 0.0


def test_both_sides_needs_a_citation_from_each_side() -> None:
    sides = (["1", "2"], ["3"])
    assert cites_both_sides(["2", "3"], sides)
    assert not cites_both_sides(["1", "2"], sides)


def test_only_contested_questions_have_sides_and_both_need_papers() -> None:
    DevQuestion.model_validate(question(type="contested", sides=[["1"], ["2"]]))
    with pytest.raises(ValueError, match="only they"):
        DevQuestion.model_validate(question(sides=[["1"], ["2"]]))
    with pytest.raises(ValueError, match="only they"):
        DevQuestion.model_validate(question(type="contested"))
    with pytest.raises(ValueError, match="both sides"):
        DevQuestion.model_validate(question(type="contested", sides=[["1"], []]))


def test_repeated_ids_are_rejected(tmp_path: Path) -> None:
    path = tmp_path / "dev.jsonl"
    path.write_text("\n".join(json.dumps(question()) for _ in range(2)))
    with pytest.raises(ValueError, match="repeated"):
        load_dev_questions(path)


def test_the_dev_sets_load_and_do_not_overlap_the_test_or_router_sets() -> None:
    dev = load_dev_questions()
    router = load_router_questions(DEV_ROUTER)
    assert len(dev) == 25 and len(router) == 30
    assert sum(q.type == "contested" for q in dev) == 7
    others = set()
    for name in ("eval_questions", "router_questions", "router_heldout"):
        for line in (DATASETS / f"{name}.jsonl").read_text().splitlines():
            others.add(" ".join(json.loads(line)["question"].lower().split()))
    mine = [" ".join(q.question.lower().split()) for q in [*dev, *router]]
    assert not set(mine) & others


def test_report_lists_router_retrieval_and_answer_results() -> None:
    report = DevReport(
        label="baseline",
        flags={},
        router_correct=29,
        router_total=30,
        router_wrong=["dr10 expected graph, chose vector"],
        retrieval=[
            RetrievalRow(question_id="d1", recall=1.0, reciprocal_rank=1.0, retrieved=["1"]),
            RetrievalRow(question_id="d2", recall=0.0, reciprocal_rank=0.0, retrieved=[]),
        ],
        answers=[
            AnswerRow(
                question_id="d1",
                type="contested",
                route="graph",
                abstained=False,
                cited=["1", "3"],
                both_sides=True,
                citation_warnings=1,
            ),
            AnswerRow(
                question_id="d2",
                type="fact",
                route="vector",
                abstained=True,
                cited=[],
                both_sides=None,
                citation_warnings=0,
            ),
        ],
    )

    text = format_dev_report(report)

    assert "29 correct" in text and "dr10 expected graph" in text
    assert "recall@8 0.500, MRR 0.500" in text
    assert "abstained 1 (d2)" in text
    assert "Both sides cited: 1 of 1 contested" in text
    assert "Citation verifier warnings: 1" in text
