from typing import Any

import pytest

from backend.config import GradeThreshold, GradingConfig
from backend.graph.findings import (
    build_findings,
    collapse,
    finding_id,
    link_kind,
    representative_order,
)
from backend.graph.grading import WeightedStance, grade_finding, stance_weight

GRADING = GradingConfig(
    significance_bonus=0.25,
    agreement_threshold=0.75,
    mixed_share=0.5,
    high=GradeThreshold(min_weight=2.0, min_papers=2),
    moderate=GradeThreshold(min_weight=1.0),
)
WEIGHTS = {"Meta-Analysis": 1.0, "Randomized Controlled Trial": 0.8, "default": 0.3}
KEY = "tx:ent:Chemical:metformin>ent:Disease:hirsutism"


def claim(pmid: str, n: int = 0, polarity: int = 1, **overrides: Any) -> dict[str, Any]:
    row: dict[str, Any] = {
        "claim_id": f"{pmid}:c{n}",
        "pmid": pmid,
        "claim_type": "treatment_effect",
        "polarity": polarity,
        "significant": True,
        "effect_size": None,
        "section": "RESULTS",
        "position": n,
        "canonical_finding_key": KEY,
        "finding_id": finding_id("pcos", KEY),
        "canonical_subject_key": "ent:Chemical:metformin",
        "canonical_outcome_key": "ent:Disease:hirsutism",
        "canonical_comparator_key": None,
    }
    row.update(overrides)
    return row


@pytest.mark.parametrize(
    ("polarities", "stance"),
    [([1], 1), ([0, 0], 0), ([-1, -1, -1], -1), ([1, 0], "mixed"), ([1, -1, 1], "mixed")],
)
def test_one_stance_per_paper(polarities: list[int], stance: object) -> None:
    assert collapse(polarities) == stance


@pytest.mark.parametrize(
    ("first", "second", "expected"),
    [
        (1, 1, ("SUPPORTS", None)),
        (0, 0, ("SUPPORTS", None)),
        (1, -1, ("CONTRADICTS", "opposite")),
        (0, 1, ("CONTRADICTS", "null_vs_effect")),
        (-1, 0, ("CONTRADICTS", "null_vs_effect")),
        ("mixed", 1, None),
    ],
)
def test_link_kinds(first: Any, second: Any, expected: object) -> None:
    assert link_kind(first, second) == expected


def test_the_representative_claim_is_a_result_with_significance_stated() -> None:
    claims = [
        claim("1", 0, section="BACKGROUND"),
        claim("1", 1, significant=None),
        claim("1", 2, effect_size="OR 2.1"),
        claim("1", 3),
    ]

    assert min(claims, key=representative_order)["claim_id"] == "1:c2"
    assert min(claims[:2], key=representative_order)["claim_id"] == "1:c1"


def test_build_findings_collapses_stances_and_links_papers() -> None:
    claims = [
        claim("1", 0, polarity=1),
        claim("1", 1, polarity=1, section=None),
        claim("2", 0, polarity=0),
        claim("3", 0, polarity=1, significant=None),
        claim("4", 0, polarity=1),
        claim("4", 1, polarity=0),
    ]
    study_types = {
        "1": "Meta-Analysis",
        "2": "Randomized Controlled Trial",
        "3": "Other",
        "4": "Other",
    }

    rows = build_findings(claims, study_types, WEIGHTS, GRADING, "pcos")

    stances = {s["pmid"]: s for s in rows.stances}
    assert {pmid: s["stance"] for pmid, s in stances.items()} == {
        "1": "+1",
        "2": "0",
        "3": "+1",
        "4": "mixed",
    }
    assert stances["1"]["representative"] == "1:c0"
    assert stances["1"]["claims"] == 2
    assert (stances["1"]["weight"], stances["3"]["weight"]) == (1.25, 0.3)
    assert stances["4"]["polarity"] is None
    assert rows.supports == [
        {"source": "1:c0", "target": "3:c0", "finding_id": "pcos:" + KEY, "kind": None}
    ]
    assert sorted((r["source"], r["target"], r["kind"]) for r in rows.contradicts) == [
        ("1:c0", "2:c0", "null_vs_effect"),
        ("2:c0", "3:c0", "null_vs_effect"),
    ]
    [finding] = rows.findings
    assert (finding["finding_id"], finding["key"], finding["condition"]) == (
        "pcos:" + KEY,
        KEY,
        "pcos",
    )
    assert (finding["papers"], finding["claims"], finding["papers_mixed"]) == (4, 6, 1)


def test_papers_on_different_findings_are_never_linked() -> None:
    other = "tx:ent:Chemical:metformin>txt:bmi"
    claims = [
        claim("1"),
        claim("2", canonical_finding_key=other, finding_id=finding_id("pcos", other)),
    ]

    rows = build_findings(claims, {"1": "Other", "2": "Other"}, WEIGHTS, GRADING, "pcos")

    assert len(rows.findings) == 2
    assert rows.supports == rows.contradicts == []


def test_stance_weight_adds_the_significance_bonus() -> None:
    assert stance_weight(0.8, True, GRADING) == pytest.approx(1.0)
    assert stance_weight(0.8, False, GRADING) == 0.8


def grade(*stances: tuple[Any, float]) -> Any:
    return grade_finding([WeightedStance(s, w) for s, w in stances], GRADING)


@pytest.mark.parametrize(
    ("stances", "expected"),
    [
        # Two significant RCTs reach exactly 2.0.
        ([(1, 1.0), (1, 1.0)], "High"),
        # A meta-analysis with an RCT, and a small dissent that keeps agreement at 0.75.
        ([(1, 1.25), (1, 0.8), (0, 0.675)], "High"),
        # One paper never reaches High, however heavy.
        ([(1, 2.5)], "Moderate"),
        ([(1, 1.25)], "Moderate"),
        ([(-1, 1.0)], "Moderate"),
        ([(1, 0.5), (1, 0.4)], "Low"),
        ([(0, 0.3)], "Low"),
        # Agreement just under 0.75.
        ([(1, 1.25), (1, 0.8), (0, 0.7)], "Conflicting"),
        ([(1, 1.0), (0, 1.25)], "Conflicting"),
        ([(1, 1.0), (-1, 1.0)], "Conflicting"),
        ([("mixed", 1.0)], "Conflicting"),
        # A mixed paper counts at half its weight: 1.25 / (1.25 + 0.625) = 0.67.
        ([(1, 1.25), ("mixed", 1.25)], "Conflicting"),
        # 2.5 / (2.5 + 0.625) = 0.8, where counting the mixed paper in full would give 0.67.
        ([(1, 1.25), (1, 1.25), ("mixed", 1.25)], "High"),
    ],
)
def test_grading_thresholds(stances: list[tuple[Any, float]], expected: str) -> None:
    assert grade(*stances).grade == expected


def test_grade_records_weights_direction_and_contest() -> None:
    result = grade((1, 1.0), (0, 1.25), ("mixed", 0.3))

    assert result.direction == 0
    assert (result.weight_positive, result.weight_null, result.weight_mixed) == (1.0, 1.25, 0.3)
    assert (result.papers_positive, result.papers_null, result.papers_mixed) == (1, 1, 1)
    # The mixed paper adds half its weight (0.15) to the total of 2.4.
    assert result.agreement == pytest.approx(1.25 / 2.4, abs=1e-4)
    assert result.contested_weight == pytest.approx(1.15)


def test_a_finding_of_only_mixed_papers_has_no_direction() -> None:
    result = grade(("mixed", 0.8))

    assert (result.direction, result.agreement, result.grade) == (None, 0.0, "Conflicting")
