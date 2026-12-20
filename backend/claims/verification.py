from collections.abc import Collection, Mapping
from typing import NamedTuple

from backend.claims.models import DIRECTIONS, ExtractedClaim, RejectionReason
from backend.retrieval.records import Sentence


class Rejection(NamedTuple):
    reason: RejectionReason
    detail: str


def normalize_whitespace(text: str) -> str:
    return " ".join(text.split())


def verify_claim(
    claim: ExtractedClaim,
    sentences: Mapping[str, Sentence],
    sent_ids: Collection[str],
) -> Rejection | None:
    """Returns why the claim must be rejected, or None when it can be kept.

    sentences holds every sentence of the paper by id; sent_ids those shown to the LLM."""
    sentence = sentences.get(claim.sentence_id)
    if sentence is None:
        return Rejection("unknown_sentence", f"{claim.sentence_id} is not a sentence of the paper")
    if claim.sentence_id not in sent_ids:
        return Rejection("sentence_not_sent", f"{claim.sentence_id} was not sent for extraction")
    quote = normalize_whitespace(claim.quote)
    if not quote or quote not in normalize_whitespace(sentence.text):
        return Rejection("quote_not_in_sentence", f"quote is not in {claim.sentence_id}")
    if claim.direction not in DIRECTIONS[claim.claim_type]:
        return Rejection(
            "invalid_direction", f"{claim.direction} is not a direction for {claim.claim_type}"
        )
    return None
