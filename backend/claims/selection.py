import re
from collections.abc import Sequence

from backend.retrieval.records import Sentence, StoredPaper

# Labels that carry findings. Labels for measures, methods or implications ("MAIN OUTCOME
# MEASURES", "SYNTHESIS METHODS", "WIDER IMPLICATIONS OF THE FINDINGS") are excluded even when
# they share a word with one.
_FINDINGS_WORDS = re.compile(r"RESULT|FINDING|CONCLU|INTERPRET|SUMMARY ANSWER")
_FINDINGS_LABELS = frozenset(
    {"OUTCOMES", "MAIN OUTCOMES", "DATA SYNTHESIS", "EVIDENCE SYNTHESIS", "SYNTHESIS"}
)
_NON_FINDINGS_WORDS = re.compile(r"MEASURE|IMPLICATION")
# Labels that do not structure an abstract: an abstract with only these counts as unstructured.
_GENERIC_LABELS = frozenset({"UNLABELLED", "UNLABELED", "ABSTRACT"})


def _normalize(label: str) -> str:
    return " ".join(label.upper().split())


def is_findings_label(label: str) -> bool:
    normalized = _normalize(label)
    if _NON_FINDINGS_WORDS.search(normalized):
        return False
    return bool(_FINDINGS_WORDS.search(normalized)) or normalized in _FINDINGS_LABELS


def is_structured(sentences: Sequence[Sentence]) -> bool:
    return any(s.section and _normalize(s.section) not in _GENERIC_LABELS for s in sentences)


def select_sentences(sentences: Sequence[Sentence]) -> list[Sentence]:
    """Results and conclusions of a structured abstract; every sentence of an unstructured one,
    or of a structured one without a findings section."""
    if not is_structured(sentences):
        return list(sentences)
    selected = [s for s in sentences if s.section and is_findings_label(s.section)]
    return selected or list(sentences)


def format_paper(paper: StoredPaper, sentences: Sequence[Sentence]) -> str:
    lines = [
        f"Title: {paper.title}",
        f"Study type: {paper.study_type}",
        "",
        "Sentences:",
    ]
    lines.extend(f"[{s.sentence_id}] {s.text}" for s in sentences)
    return "\n".join(lines)
