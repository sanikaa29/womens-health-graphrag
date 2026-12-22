import string

from backend.claims.models import Direction

ENTITY_PREFIX = "ent"
TEXT_PREFIX = "txt"
TREATMENT_PREFIX = "tx"
ASSOCIATION_PREFIX = "as"

POLARITY: dict[str, int] = {
    "improves": 1,
    "increased_risk": 1,
    "worsens": -1,
    "decreased_risk": -1,
    "no_difference": 0,
    "no_association": 0,
}

# Unicode quotes and dashes that, like ASCII punctuation, carry no meaning at either end of
# a phrase.
_EDGE_PUNCTUATION = set(string.punctuation) | set("\u2018\u2019\u201c\u201d\u2013\u2014\u2026")
_BRACKETS = {")": "(", "]": "[", "}": "{"}


def entity_key(entity_type: str, identifier: str) -> str:
    """Typed, because PubTator3 identifiers repeat across types (Gene 10 and Chromosome 10)."""
    return f"{ENTITY_PREFIX}:{entity_type}:{identifier}"


def normalize_text(text: str) -> str:
    """Lowercase, collapsed spaces, and no punctuation at either end, except a closing bracket
    that closes one opened inside the phrase, as in "antral follicle count (afc)"."""
    normalized = " ".join(text.lower().split())
    start, end = 0, len(normalized)
    while start < end and normalized[start] in _EDGE_PUNCTUATION:
        start += 1
    while end > start and normalized[end - 1] in _EDGE_PUNCTUATION:
        closing = normalized[end - 1]
        opening = _BRACKETS.get(closing)
        inner = normalized[start : end - 1]
        if opening is not None and inner.count(opening) > inner.count(closing):
            break
        end -= 1
    return normalized[start:end].strip()


def text_key(text: str) -> str:
    # Text that is only punctuation keeps it, rather than collapsing into one empty key.
    normalized = normalize_text(text) or " ".join(text.lower().split())
    return f"{TEXT_PREFIX}:{normalized}"


def polarity(direction: Direction) -> int:
    return POLARITY[direction]


def finding_key(
    claim_type: str, subject_key: str, outcome_key: str, comparator_key: str | None = None
) -> str:
    """Treatment effects are directional, and one measured against an active comparator is a
    finding of its own; an association is the same finding whichever of its two concepts the
    text names first."""
    if claim_type == "treatment_effect":
        key = f"{TREATMENT_PREFIX}:{subject_key}>{outcome_key}"
        return f"{key}|vs:{comparator_key}" if comparator_key else key
    first, second = sorted((subject_key, outcome_key))
    return f"{ASSOCIATION_PREFIX}:{first}|{second}"
