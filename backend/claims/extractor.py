import json
import logging
from collections.abc import Callable, Sequence
from datetime import UTC, datetime
from typing import Any, Protocol

from pydantic import BaseModel, ValidationError

from backend.claims.linking import EntityLinker
from backend.claims.models import (
    Claim,
    ExtractedClaim,
    ExtractionMeta,
    RejectedClaim,
    RejectionReason,
    extraction_schema,
)
from backend.claims.selection import format_paper, select_sentences
from backend.claims.verification import verify_claim
from backend.llm import LLMResult
from backend.prompts.loader import Prompt
from backend.retrieval.records import Sentence, StoredEntity, StoredPaper

logger = logging.getLogger(__name__)

MAX_OUTPUT_TOKENS = 8192


class ExtractionError(Exception):
    """The LLM's reply for a paper could not be used at all; the paper should be retried."""


class Generator(Protocol):
    model: str

    def generate(
        self,
        system: str,
        prompt: str,
        *,
        json_schema: dict[str, Any] | None = None,
        max_output_tokens: int = ...,
    ) -> LLMResult: ...


class PaperExtraction(BaseModel):
    pmid: str
    claims: list[Claim]
    rejected: list[RejectedClaim]
    sentences_sent: int
    input_tokens: int
    output_tokens: int
    latency_ms: float


class ClaimExtractor:
    def __init__(
        self,
        llm: Generator,
        prompt: Prompt,
        *,
        now: Callable[[], datetime] = lambda: datetime.now(UTC),
    ) -> None:
        self._llm = llm
        self._prompt = prompt
        self._schema = extraction_schema()
        self._now = now

    def extract(
        self,
        paper: StoredPaper,
        sentences: Sequence[Sentence],
        entities: Sequence[StoredEntity],
    ) -> PaperExtraction:
        selected = select_sentences(sentences)
        result = self._generate(paper, selected)
        results = [result]
        if result.truncated:
            # Half the sentences need about half the output, so each half fits the same limit.
            if len(selected) < 2:
                raise ExtractionError(
                    f"reply truncated at {MAX_OUTPUT_TOKENS} output tokens on a single sentence"
                )
            logger.info(
                "%s: split retry after a reply truncated at %d output tokens",
                paper.pmid,
                MAX_OUTPUT_TOKENS,
            )
            middle = len(selected) // 2
            halves = [
                self._generate(paper, part) for part in (selected[:middle], selected[middle:])
            ]
            if any(half.truncated for half in halves):
                raise ExtractionError(
                    f"reply truncated at {MAX_OUTPUT_TOKENS} output tokens, also after a split"
                )
            results += halves
            items = [item for half in halves for item in _parse_items(half.text)]
        else:
            items = _parse_items(result.text)

        meta = ExtractionMeta(
            model=result.model, prompt_version=self._prompt.id, extracted_at=self._now()
        )
        by_id = {s.sentence_id: s for s in sentences}
        sent_ids = {s.sentence_id for s in selected}
        linker = EntityLinker(entities)
        claims: list[Claim] = []
        rejected: list[RejectedClaim] = []
        for item in items:
            try:
                extracted = ExtractedClaim.model_validate(item)
            except ValidationError as error:
                detail = f"{error.error_count()} schema error(s)"
                rejected.append(_rejected(paper.pmid, "invalid_schema", detail, item, meta))
                continue
            rejection = verify_claim(extracted, by_id, sent_ids)
            if rejection is not None:
                rejected.append(
                    _rejected(paper.pmid, rejection.reason, rejection.detail, item, meta)
                )
                continue
            claims.append(
                Claim(
                    **extracted.model_dump(),
                    claim_id=f"{paper.pmid}:c{len(claims)}",
                    pmid=paper.pmid,
                    subject_entity=linker.link(extracted.subject),
                    outcome_entity=linker.link(extracted.outcome),
                    meta=meta,
                )
            )
        return PaperExtraction(
            pmid=paper.pmid,
            claims=claims,
            rejected=rejected,
            sentences_sent=len(selected),
            input_tokens=sum(r.input_tokens for r in results),
            output_tokens=sum(r.output_tokens for r in results),
            latency_ms=sum(r.latency_ms for r in results),
        )

    def _generate(self, paper: StoredPaper, selected: Sequence[Sentence]) -> LLMResult:
        return self._llm.generate(
            self._prompt.text,
            format_paper(paper, selected),
            json_schema=self._schema,
            max_output_tokens=MAX_OUTPUT_TOKENS,
        )


def _parse_items(text: str) -> list[Any]:
    try:
        data = json.loads(text)
    except json.JSONDecodeError as error:
        raise ExtractionError(f"reply is not valid JSON: {error.msg}") from error
    if not isinstance(data, dict) or not isinstance(data.get("claims"), list):
        raise ExtractionError('reply has no "claims" list')
    return data["claims"]


def _rejected(
    pmid: str, reason: RejectionReason, detail: str, raw: Any, meta: ExtractionMeta
) -> RejectedClaim:
    return RejectedClaim(pmid=pmid, reason=reason, detail=detail, raw=raw, meta=meta)
