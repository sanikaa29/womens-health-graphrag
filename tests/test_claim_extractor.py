from datetime import UTC, datetime

import pytest

from backend.claims.extractor import MAX_OUTPUT_TOKENS, ClaimExtractor, ExtractionError
from backend.claims.models import EntityLink, extraction_schema
from backend.prompts.loader import Prompt
from tests.factories import make_entity, make_sentences, make_stored_paper
from tests.fake_llm import FakeLLM, Replies, Truncated, claim_item

PROMPT = Prompt(name="extract_claims", version="v1", text="Extract findings.")
NOW = datetime(2026, 12, 20, tzinfo=UTC)
PAPER = make_stored_paper("1", title="Metformin in PCOS", study_type="Randomized Controlled Trial")
SENTENCES = make_sentences(
    "1",
    [
        ("METHODS", "Women were randomized to metformin or placebo."),
        ("RESULTS", "Metformin reduced insulin resistance compared with placebo."),
        ("CONCLUSIONS", "Metformin is effective."),
    ],
)
ENTITIES = [
    make_entity("MESH:D008687", ["metformin"], pmid="1", concept_name="Metformin"),
    make_entity(
        "MESH:D007333", ["insulin resistance"], pmid="1", type="Disease", concept_name="IR"
    ),
]


def extract(llm: FakeLLM):
    return ClaimExtractor(llm, PROMPT, now=lambda: NOW).extract(PAPER, SENTENCES, ENTITIES)


def test_sends_prompt_selected_sentences_and_schema() -> None:
    llm = FakeLLM({"1": []})

    extract(llm)

    [call] = llm.calls
    assert call["system"] == "Extract findings."
    assert "Study type: Randomized Controlled Trial" in call["prompt"]
    assert "[1:s1] Metformin reduced" in call["prompt"]
    assert "[1:s0]" not in call["prompt"]
    assert call["json_schema"] == extraction_schema()
    assert call["max_output_tokens"] == MAX_OUTPUT_TOKENS == 8192


def test_kept_claims_get_ids_entities_and_metadata() -> None:
    llm = FakeLLM({"1": [claim_item("1", 1, "Metformin reduced insulin resistance")]})

    result = extract(llm)

    [claim] = result.claims
    assert claim.claim_id == "1:c0"
    assert claim.pmid == "1"
    assert claim.subject_entity == EntityLink(identifier="MESH:D008687", concept_name="Metformin")
    assert claim.outcome_entity == EntityLink(identifier="MESH:D007333", concept_name="IR")
    assert (claim.meta.model, claim.meta.prompt_version) == ("fake-model", "extract_claims_v1")
    assert claim.meta.extracted_at == NOW
    assert (result.sentences_sent, result.input_tokens, result.output_tokens) == (2, 100, 20)


def test_rejected_claims_keep_the_raw_item_and_reason() -> None:
    items = [
        claim_item("1", 1, "Metformin lowered insulin resistance"),
        claim_item("1", 0, "Women were randomized"),
        claim_item("1", 2, "Metformin is effective", direction="increased_risk"),
        {"sentence_id": "1:s1"},
        claim_item("1", 2, "Metformin is effective"),
    ]

    result = extract(FakeLLM({"1": items}))

    assert [r.reason for r in result.rejected] == [
        "quote_not_in_sentence",
        "sentence_not_sent",
        "invalid_direction",
        "invalid_schema",
    ]
    assert result.rejected[0].raw == items[0]
    assert [c.claim_id for c in result.claims] == ["1:c0"]


def test_empty_list_is_a_valid_result() -> None:
    result = extract(FakeLLM({"1": []}))

    assert (result.claims, result.rejected) == ([], [])


@pytest.mark.parametrize(
    ("reply", "message"),
    [("not json", "not valid JSON"), ('{"findings": []}', 'no "claims" list'), ("[]", "claims")],
)
def test_unusable_reply_raises(reply: str, message: str) -> None:
    with pytest.raises(ExtractionError, match=message):
        extract(FakeLLM({"1": reply}))


def test_truncated_reply_is_retried_once_as_two_halves(caplog: pytest.LogCaptureFixture) -> None:
    llm = FakeLLM(
        {
            "1": Replies(
                [
                    Truncated([claim_item("1", 1, "Metformin reduced insulin resistance")]),
                    [claim_item("1", 1, "Metformin reduced insulin resistance")],
                    [
                        claim_item("1", 2, "Metformin is effective"),
                        claim_item("1", 2, "not in the sentence"),
                    ],
                ]
            )
        }
    )

    with caplog.at_level("INFO"):
        result = extract(llm)

    first, half1, half2 = (call["prompt"] for call in llm.calls)
    assert "[1:s1]" in first and "[1:s2]" in first
    assert "[1:s1]" in half1 and "[1:s2]" not in half1
    assert "[1:s2]" in half2 and "[1:s1]" not in half2
    assert [c.claim_id for c in result.claims] == ["1:c0", "1:c1"]
    assert [c.sentence_id for c in result.claims] == ["1:s1", "1:s2"]
    assert [r.reason for r in result.rejected] == ["quote_not_in_sentence"]
    assert (result.sentences_sent, result.input_tokens, result.output_tokens) == (2, 300, 60)
    assert "1: split retry" in caplog.text


def test_a_half_that_is_still_truncated_fails_the_paper() -> None:
    llm = FakeLLM({"1": Replies([Truncated([]), [], Truncated([])])})

    with pytest.raises(ExtractionError, match="also after a split"):
        extract(llm)
    assert len(llm.calls) == 3


def test_a_truncated_single_sentence_cannot_be_split() -> None:
    sentence = make_sentences("1", [(None, "Metformin is effective.")])
    llm = FakeLLM({"1": Truncated([])})

    with pytest.raises(ExtractionError, match="single sentence"):
        ClaimExtractor(llm, PROMPT, now=lambda: NOW).extract(PAPER, sentence, ENTITIES)
    assert len(llm.calls) == 1
