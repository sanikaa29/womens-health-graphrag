from typing import Any

import pytest

from backend.claims.models import ExtractedClaim
from backend.claims.verification import verify_claim
from tests.factories import make_sentences

SENTENCES = make_sentences(
    "1",
    [
        ("METHODS", "Women were randomized to metformin or placebo."),
        ("RESULTS", "Metformin  reduced HOMA-IR (MD -0.52, 95% CI -0.80 to -0.24)."),
        ("RESULTS", "There was no significant difference in BMI."),
    ],
)
BY_ID = {s.sentence_id: s for s in SENTENCES}
SENT_IDS = {"1:s1", "1:s2"}


def claim(**overrides: Any) -> ExtractedClaim:
    values: dict[str, Any] = {
        "sentence_id": "1:s1",
        "quote": "Metformin  reduced HOMA-IR",
        "claim_type": "treatment_effect",
        "subject": "metformin",
        "comparator": "placebo",
        "outcome": "HOMA-IR",
        "population": "women with PCOS",
        "direction": "improves",
        "significant": None,
        "effect_size": "MD -0.52, 95% CI -0.80 to -0.24",
    }
    values.update(overrides)
    return ExtractedClaim.model_validate(values)


def test_valid_claim_is_kept() -> None:
    assert verify_claim(claim(), BY_ID, SENT_IDS) is None


@pytest.mark.parametrize(
    "quote",
    [
        "Metformin reduced HOMA-IR",
        "Metformin\nreduced   HOMA-IR",
        "  Metformin  reduced HOMA-IR (MD -0.52, 95% CI -0.80 to -0.24).  ",
    ],
)
def test_whitespace_differences_are_ignored(quote: str) -> None:
    assert verify_claim(claim(quote=quote), BY_ID, SENT_IDS) is None


@pytest.mark.parametrize(
    "quote",
    [
        "metformin reduced HOMA-IR",
        "Metformin reduced HOMA IR",
        "Metformin reduced HOMA\u2013IR",
        "Metformin lowered HOMA-IR",
        "MD -0.52, 95% CI -0.80 - -0.24",
        "",
        "   ",
    ],
)
def test_quote_must_appear_exactly(quote: str) -> None:
    rejection = verify_claim(claim(quote=quote), BY_ID, SENT_IDS)

    assert rejection is not None
    assert rejection.reason == "quote_not_in_sentence"


def test_quote_from_another_sentence_is_rejected() -> None:
    rejection = verify_claim(
        claim(sentence_id="1:s2", quote="Metformin reduced HOMA-IR"), BY_ID, SENT_IDS
    )

    assert rejection is not None
    assert rejection.reason == "quote_not_in_sentence"


def test_unknown_sentence_is_rejected() -> None:
    rejection = verify_claim(claim(sentence_id="1:s9"), BY_ID, SENT_IDS)

    assert rejection is not None
    assert rejection.reason == "unknown_sentence"


def test_sentence_that_was_not_sent_is_rejected() -> None:
    rejection = verify_claim(
        claim(sentence_id="1:s0", quote="Women were randomized"), BY_ID, SENT_IDS
    )

    assert rejection is not None
    assert rejection.reason == "sentence_not_sent"


@pytest.mark.parametrize(
    ("claim_type", "direction"),
    [
        ("treatment_effect", "increased_risk"),
        ("treatment_effect", "no_association"),
        ("association", "improves"),
        ("association", "no_difference"),
    ],
)
def test_direction_must_match_claim_type(claim_type: str, direction: str) -> None:
    rejection = verify_claim(claim(claim_type=claim_type, direction=direction), BY_ID, SENT_IDS)

    assert rejection is not None
    assert rejection.reason == "invalid_direction"


@pytest.mark.parametrize(
    ("claim_type", "direction"),
    [
        ("treatment_effect", "worsens"),
        ("treatment_effect", "no_difference"),
        ("association", "increased_risk"),
        ("association", "decreased_risk"),
        ("association", "no_association"),
    ],
)
def test_valid_directions(claim_type: str, direction: str) -> None:
    assert verify_claim(claim(claim_type=claim_type, direction=direction), BY_ID, SENT_IDS) is None
