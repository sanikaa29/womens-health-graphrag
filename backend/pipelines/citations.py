import re
from collections import defaultdict

from backend.pipelines.schemas import QueryResponse

VERIFIER_PREFIX = "Citation not supported by its source"
# A cited sentence shares less than this share of its content words with its sources.
MIN_OVERLAP = 0.25
# Words are compared by their first letters, so that "ovulatory" matches "ovulation".
STEM_CHARS = 5
MIN_WORD_CHARS = 4

_SENTENCE_END = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"(])")
_TAG = re.compile(r"\[PMID:(\d+)\]")
_WORD = re.compile(r"[a-z][a-z'-]*")
_NUMBER = re.compile(r"\d+(?:\.\d+)?")
_YEAR = re.compile(r"^(19|20)\d\d$")
# fmt: off
_STOPWORDS = frozenset({
    "about", "above", "after", "again", "against", "also", "although", "among", "another",
    "because", "been", "before", "being", "below", "between", "both", "could", "does",
    "doing", "during", "each", "either", "every", "from", "further", "have", "having",
    "here", "however", "into", "itself", "less", "many", "more", "most", "much", "neither",
    "other", "over", "same", "should", "since", "some", "such", "than", "that", "their",
    "them", "then", "there", "these", "they", "this", "those", "though", "through", "under",
    "until", "upon", "very", "were", "what", "when", "where", "whether", "which", "while",
    "whom", "whose", "with", "within", "without", "would", "women", "woman", "studies",
    "study", "evidence", "found", "shows", "showed", "show", "reported", "report",
    "suggest", "suggests", "suggested", "associated", "association", "compared", "results",
    "result", "patients", "participants",
})
# fmt: on


def _stems(text: str) -> set[str]:
    return {
        word[:STEM_CHARS]
        for word in _WORD.findall(text.lower())
        if len(word) >= MIN_WORD_CHARS and word not in _STOPWORDS
    }


def _numbers(text: str) -> set[str]:
    """Numbers that carry a result: decimals and integers of two or more digits, years aside.
    Decimals are compared by value, so that 0.50 matches 0.5."""
    found = set()
    for number in _NUMBER.findall(text):
        if "." in number:
            found.add(str(float(number)))
        elif len(number) >= 2 and not _YEAR.match(number):
            found.add(number)
    return found


def source_texts(response: QueryResponse) -> dict[str, str]:
    """Everything the answer could draw on for each PMID: retrieved chunks, the paper's title,
    and the quotes, concept names, grade and agreement of the findings it is evidence for."""
    texts: dict[str, list[str]] = defaultdict(list)
    for chunk in response.sources:
        texts[chunk.pmid] += [chunk.title, chunk.text]
    for citation in response.citations:
        texts[citation.pmid].append(citation.title)
    for finding in response.findings or []:
        about = [
            finding.subject,
            finding.outcome,
            finding.comparator or "",
            f"evidence graph grades this finding {finding.grade}",
            f"{round(finding.agreement * 100)}% agreement",
        ]
        for paper in finding.supporting + finding.contradicting + finding.mixed:
            texts[paper.pmid] += [*about, paper.quote or ""]
    return {pmid: "\n".join(parts) for pmid, parts in texts.items()}


def verify_citations(response: QueryResponse) -> list[str]:
    """Warnings for cited sentences whose numbers are missing from every cited source, or that
    share too few content words with them. Rule-based; it changes nothing in the answer."""
    if response.insufficient_evidence:
        return []
    texts = source_texts(response)
    warnings = []
    for paragraph in response.answer.split("\n"):
        for sentence in _SENTENCE_END.split(paragraph.strip()):
            pmids = list(dict.fromkeys(_TAG.findall(sentence)))
            if not pmids:
                continue
            claim = _TAG.sub("", sentence)
            evidence = "\n".join(texts.get(pmid, "") for pmid in pmids)
            cited = ", ".join(pmids)
            missing = sorted(_numbers(claim) - _numbers(evidence))
            if missing:
                warnings.append(
                    f"{VERIFIER_PREFIX}: PMID {cited}: {', '.join(missing)} not in the source"
                )
                continue
            words = _stems(claim)
            if words and len(words & _stems(evidence)) / len(words) < MIN_OVERLAP:
                warnings.append(f"{VERIFIER_PREFIX}: PMID {cited}: little shared wording")
    return warnings
