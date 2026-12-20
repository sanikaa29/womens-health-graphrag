from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, Field

ClaimType = Literal["treatment_effect", "association"]
Direction = Literal[
    "improves",
    "worsens",
    "no_difference",
    "increased_risk",
    "decreased_risk",
    "no_association",
]
DIRECTIONS: dict[str, frozenset[str]] = {
    "treatment_effect": frozenset({"improves", "worsens", "no_difference"}),
    "association": frozenset({"increased_risk", "decreased_risk", "no_association"}),
}
RejectionReason = Literal[
    "invalid_schema",
    "unknown_sentence",
    "sentence_not_sent",
    "quote_not_in_sentence",
    "invalid_direction",
]


# A claim as the LLM returns it; identifiers, entities and metadata are added later. Its field
# descriptions are part of the JSON schema the LLM receives.
class ExtractedClaim(BaseModel):
    sentence_id: str = Field(description="id of the sentence that states the finding")
    quote: str = Field(description="fragment copied exactly from that sentence")
    claim_type: ClaimType
    subject: str = Field(description="intervention or exposure")
    comparator: str | None = Field(description="comparison group or treatment, if any")
    outcome: str
    population: str
    direction: Direction
    significant: bool | None = Field(description="null when significance is not stated")
    effect_size: str | None = Field(description="effect estimate copied from the text, if any")


class ExtractionOutput(BaseModel):
    claims: list[ExtractedClaim]


class EntityLink(BaseModel):
    identifier: str
    concept_name: str | None


class ExtractionMeta(BaseModel):
    model: str
    prompt_version: str
    extracted_at: datetime


class Claim(ExtractedClaim):
    claim_id: str
    pmid: str
    subject_entity: EntityLink | None
    outcome_entity: EntityLink | None
    meta: ExtractionMeta


class RejectedClaim(BaseModel):
    pmid: str
    reason: RejectionReason
    detail: str
    # As returned by the LLM, which may not match the ExtractedClaim schema.
    raw: Any
    meta: ExtractionMeta


def extraction_schema() -> dict[str, Any]:
    """JSON schema sent to the LLM: ExtractionOutput with definitions inlined, since structured
    output support for $ref differs between providers."""
    schema = ExtractionOutput.model_json_schema()
    definitions = schema.pop("$defs", {})

    def inline(node: Any) -> Any:
        if isinstance(node, dict):
            if "$ref" in node:
                return inline(definitions[node["$ref"].split("/")[-1]])
            return {key: inline(value) for key, value in node.items() if key != "title"}
        if isinstance(node, list):
            return [inline(item) for item in node]
        return node

    return inline(schema)
