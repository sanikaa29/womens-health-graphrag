import re
from typing import NamedTuple

from backend.retrieval.records import Sentence
from ingestion.pubmed_parser import Paper

# Matched case-sensitively, also with a capital first letter, so that all-caps terms such as
# MR (miscarriage rate), MS (metabolic syndrome) or NO (nitric oxide) can still end a sentence.
ABBREVIATIONS = frozenset(
    {
        "al",
        "approx",
        "ca",
        "cf",
        "co",
        "corp",
        "d.f",
        "dept",
        "dr",
        "e.g",
        "eq",
        "eqs",
        "fig",
        "figs",
        "i.e",
        "inc",
        "incl",
        "jr",
        "ltd",
        "mr",
        "mrs",
        "ms",
        "no",
        "nos",
        "pp",
        "prof",
        "ref",
        "refs",
        "resp",
        "sp",
        "spp",
        "st",
        "subsp",
        "suppl",
        "tab",
        "var",
        "viz",
        "vol",
        "vs",
    }
)

# Terminal punctuation, optionally closed by quotes or brackets, followed by whitespace; or a
# full stop that joins two sentences without a space, as in "loss.Conclusion".
# Decimals such as 0.05 never match because the dot is followed by a digit.
_TERMINATOR = re.compile(r"[.?!]+[\"'\u201d\u2019)\]]*(?=\s)|(?<=[a-z%)\]])\.(?=[A-Z][a-z])")
_LINE = re.compile(r"[^\n]+")
_NON_SPACE = re.compile(r"\S")
_CONTINUATION = re.compile(r"[a-z,;:%)\]]")
# Lowercase-initial terms such as mRNA, hCG or mTOR can still open a sentence.
_MIXED_CASE_TERM = re.compile(r"[a-z]+[A-Z]")
_LEADING_BRACKETS = "([{\"'\u201c\u2018"


class AbstractPart(NamedTuple):
    label: str | None
    start: int
    end: int


def abstract_parts(paper: Paper) -> list[AbstractPart]:
    """Locates each section body in paper.abstract, which joins sections as "LABEL: text"."""
    whole = [AbstractPart(None, 0, len(paper.abstract))]
    if not paper.abstract_sections:
        return whole
    parts: list[AbstractPart] = []
    offset = 0
    for section in paper.abstract_sections:
        start = offset + (len(section.label) + 2 if section.label else 0)
        end = start + len(section.text)
        if paper.abstract[start:end] != section.text:
            return whole
        parts.append(AbstractPart(section.label, start, end))
        offset = end + 1
    return parts


def _ends_with_abbreviation(text: str, line_start: int, terminator: re.Match[str]) -> bool:
    if not terminator.group().startswith("."):
        return False
    word_start = max(text.rfind(" ", line_start, terminator.start()) + 1, line_start)
    word = text[word_start : terminator.start()].lstrip(_LEADING_BRACKETS)
    return word in ABBREVIATIONS or word[:1].lower() + word[1:] in ABBREVIATIONS


def _append_span(spans: list[tuple[int, int]], text: str, start: int, end: int) -> None:
    while start < end and text[start].isspace():
        start += 1
    while end > start and text[end - 1].isspace():
        end -= 1
    if start < end:
        spans.append((start, end))


def sentence_spans(text: str, start: int = 0, end: int | None = None) -> list[tuple[int, int]]:
    """Returns (start, end) offsets of the sentences in text[start:end].

    Line breaks always end a sentence."""
    end = len(text) if end is None else end
    spans: list[tuple[int, int]] = []
    for line in _LINE.finditer(text, start, end):
        sentence_start = line.start()
        for terminator in _TERMINATOR.finditer(text, line.start(), line.end()):
            following = _NON_SPACE.search(text, terminator.end(), line.end())
            if following is None:
                break
            continues = _CONTINUATION.match(text, following.start()) and not (
                _MIXED_CASE_TERM.match(text, following.start())
            )
            if continues or _ends_with_abbreviation(text, line.start(), terminator):
                continue
            _append_span(spans, text, sentence_start, terminator.end())
            sentence_start = following.start()
        _append_span(spans, text, sentence_start, line.end())
    return spans


def split_sentences(text: str) -> list[str]:
    return [text[start:end] for start, end in sentence_spans(text)]


def abstract_sentences(paper: Paper) -> list[Sentence]:
    sentences: list[Sentence] = []
    for part in abstract_parts(paper):
        for start, end in sentence_spans(paper.abstract, part.start, part.end):
            position = len(sentences)
            sentences.append(
                Sentence(
                    sentence_id=f"{paper.pmid}:s{position}",
                    pmid=paper.pmid,
                    section=part.label,
                    position=position,
                    start_char=start,
                    end_char=end,
                    text=paper.abstract[start:end],
                )
            )
    return sentences
