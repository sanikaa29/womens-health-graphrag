import re
from collections.abc import Iterable, Sequence

import numpy as np
from pydantic import BaseModel

from backend.evaluation.dataset import CITATION, EvalQuestion
from backend.pipelines.graph_rag import MAX_BACKGROUND
from backend.pipelines.schemas import FindingOut, QueryResponse
from backend.pipelines.vector_rag import LLM_ABSTENTION
from backend.retrieval.retriever import RetrievedChunk

_SENTENCE_END = re.compile(r"(?<=[.!?])\s+(?=[A-Z\[])")
_LEADING_TAGS = re.compile(r"^(?:\s*\[PMID:\d+\])+\s*")
_SPACE_BEFORE_STOP = re.compile(r"\s+([.!?,;:])")
_TAG_GROUP = re.compile(r"(?:\s*\[PMID:\d+\])+")
# "The evidence graph grades this finding High", "graded as Conflicting", "is graded Low", but
# not a study's own quality rating such as "graded as low quality".
_GRADE = r"(High|Moderate|Low|Conflicting)\b(?!\s*-?\s*(?:quality|certainty))"
GRADE_STATEMENT = re.compile(
    r"\b(?:the evidence graph grades (?:this|the|these) findings?\s+(?:that\s.+?\s+as\s+|as\s+)?"
    r"|(?:(?:is|are|was|were)\s+)?graded\s+(?:as\s+)?)" + _GRADE,
    re.IGNORECASE,
)
# "The evidence graph grades the finding that metformin improves X as Moderate" carries a claim
# inside the grade statement.
_GRADED_CLAIM = re.compile(
    r"\bthe evidence graph grades (?:this|the|these) findings?\s+that\s+(?P<claim>.+?)\s+as\s+"
    + _GRADE,
    re.IGNORECASE,
)
_GRADE_CLAUSE = re.compile(
    GRADE_STATEMENT.pattern + r"(?:\s+that\b|\s*,(?:\s*(?:and|but)\b)?)?\s*", re.IGNORECASE
)


class CitedSentence(BaseModel):
    text: str
    pmids: list[str]


class CitedClause(BaseModel):
    """The text a group of citations is attached to: everything since the previous group in
    the same sentence. The whole sentence is kept for context."""

    sentence: str
    text: str
    pmids: list[str]


def abstained(response: QueryResponse) -> bool:
    return (
        response.insufficient_evidence
        or response.answer.strip() == LLM_ABSTENTION
        or response.route in ("abstain", "safety")
    )


def answered_from_graph(response: QueryResponse) -> bool:
    return response.pipeline == "graph" or response.route == "graph"


def chunk_context(chunk: RetrievedChunk) -> str:
    return f"PMID {chunk.pmid} ({chunk.study_type}, {chunk.year}): {chunk.text}"


def finding_context(finding: FindingOut) -> str:
    head = f"{finding.subject} -> {finding.outcome}"
    if finding.comparator:
        head += f" vs {finding.comparator}"
    lines = [
        f"Finding: {head} ({finding.claim_type.replace('_', ' ')}); grade {finding.grade}, "
        f"agreement {finding.agreement:.2f}"
    ]
    for paper in [*finding.supporting, *finding.contradicting, *finding.mixed]:
        lines.append(
            f"- PMID {paper.pmid} ({paper.study_type}, {paper.year}), stance {paper.stance}: "
            f'"{paper.quote}"'
        )
    return "\n".join(lines)


def contexts(response: QueryResponse) -> list[str]:
    """The evidence the answer was written from: findings first and up to five background
    chunks on the graph route, the passing chunks on the vector route."""
    if response.route in ("abstain", "safety"):
        return []
    passing = [c for c in response.sources if not c.low_relevance]
    if answered_from_graph(response):
        findings = [finding_context(f) for f in response.findings or []]
        return findings + [chunk_context(c) for c in passing[:MAX_BACKGROUND]]
    return [chunk_context(c) for c in passing]


def paper_text(response: QueryResponse, pmid: str) -> str:
    """What the answer's context holds about one paper: its chunks and its finding quotes,
    under a line with the paper's study type and year."""
    chunks = [c for c in response.sources if c.pmid == pmid and not c.low_relevance]
    parts = [c.text for c in chunks]
    described: tuple[str, int | None] | None = (
        (chunks[0].study_type, chunks[0].year) if chunks else None
    )
    for finding in response.findings or []:
        for paper in [*finding.supporting, *finding.contradicting, *finding.mixed]:
            if paper.pmid == pmid:
                parts.append(f"{finding.subject} -> {finding.outcome}: {paper.quote}")
                described = described or (paper.study_type, paper.year)
    if not parts:
        return ""
    study_type, year = described or ("study type unknown", None)
    head = f"PMID {pmid} ({study_type}, {year or 'year unknown'})"
    return "\n".join([head, *dict.fromkeys(parts)])


def strip_citations(text: str) -> str:
    return _SPACE_BEFORE_STOP.sub(r"\1", re.sub(r"\s+", " ", CITATION.sub("", text))).strip()


def _raw_sentences(answer: str) -> list[str]:
    """Sentences with their tags still in place; tags that open a piece after a full stop
    belong to the sentence before it."""
    sentences: list[str] = []
    for piece in _SENTENCE_END.split(answer.strip()):
        leading = _LEADING_TAGS.match(piece)
        if leading and sentences:
            sentences[-1] += " " + leading.group(0).strip()
            piece = piece[leading.end() :]
        if re.search(r"\w", CITATION.sub("", piece)):
            sentences.append(piece)
    return sentences


def split_sentences(answer: str) -> list[CitedSentence]:
    return [
        CitedSentence(text=strip_citations(raw), pmids=list(dict.fromkeys(CITATION.findall(raw))))
        for raw in _raw_sentences(answer)
    ]


def cited_sentences(answer: str) -> list[CitedSentence]:
    return [s for s in split_sentences(answer) if s.pmids]


def _clauses(raw: str) -> list[CitedClause]:
    sentence = strip_citations(raw)
    clauses: list[CitedClause] = []
    start = 0
    for group in _TAG_GROUP.finditer(raw):
        text = re.sub(r"^\W+", "", strip_citations(raw[start : group.start()]))
        pmids = list(dict.fromkeys(CITATION.findall(group.group(0))))
        start = group.end()
        if re.search(r"\w", text):
            clauses.append(CitedClause(sentence=sentence, text=text, pmids=pmids))
        elif clauses:
            clauses[-1].pmids += [p for p in pmids if p not in clauses[-1].pmids]
    # Uncited words after the last group finish that clause: "lowered insulin [PMID:1]
    # compared with COCP."
    tail = strip_citations(raw[start:])
    if clauses and re.search(r"\w", tail):
        clauses[-1].text = strip_citations(f"{clauses[-1].text} {tail}")
    return clauses


def cited_clauses(answer: str) -> list[CitedClause]:
    """Every citation group with the clause it is attached to, in answer order."""
    return [clause for raw in _raw_sentences(answer) for clause in _clauses(raw)]


class GradeCheck(BaseModel):
    sentence: str
    stated: str
    finding: str | None
    actual: str | None

    @property
    def resolved(self) -> bool:
        return self.actual is not None

    @property
    def matched(self) -> bool:
        return self.actual is not None and self.actual.lower() == self.stated.lower()


def grade_only(text: str) -> bool:
    """A sentence whose claim is a graph grade, with nothing after it ("For live birth, the
    evidence graph grades this finding High."): its papers cannot support it, because the
    grade comes from the graph."""
    text = _GRADED_CLAIM.sub(lambda m: m["claim"], text)
    matches = list(GRADE_STATEMENT.finditer(text))
    return bool(matches) and not re.search(r"\w", text[matches[-1].end() :])


def without_grade(text: str) -> str:
    """The sentence's claim without its grade clause, for judging against the papers."""
    text = _GRADED_CLAIM.sub(lambda m: m["claim"], text)
    rest = re.sub(r"\s+", " ", _GRADE_CLAUSE.sub("", text))
    rest = re.sub(r"^\W+", "", rest).strip()
    return rest[:1].upper() + rest[1:] if rest else rest


def _finding_label(finding: FindingOut) -> str:
    label = f"{finding.subject} -> {finding.outcome}"
    return f"{label} vs {finding.comparator}" if finding.comparator else label


def grade_checks(response: QueryResponse) -> list[GradeCheck]:
    """Each grade the answer states, compared with the grade of the finding it refers to: the
    finding sharing the most papers with the sentence's citations. A grade stated without
    citations, or citing papers of no finding, is unresolved. On a tie, the grade matches if
    any of the tied findings has it."""
    findings = response.findings or []
    checks = []
    for sentence in split_sentences(response.answer):
        for stated in GRADE_STATEMENT.findall(sentence.text):
            overlaps = [(len(set(sentence.pmids) & _finding_pmids(f)), f) for f in findings]
            best = max((n for n, _ in overlaps), default=0)
            tied = [f for n, f in overlaps if n == best and best > 0]
            chosen = next((f for f in tied if f.grade.lower() == stated.lower()), None)
            chosen = chosen or (tied[0] if tied else None)
            checks.append(
                GradeCheck(
                    sentence=sentence.text,
                    stated=stated.capitalize(),
                    finding=_finding_label(chosen) if chosen else None,
                    actual=chosen.grade if chosen else None,
                )
            )
    return checks


def _finding_pmids(finding: FindingOut) -> set[str]:
    return {p.pmid for p in [*finding.supporting, *finding.contradicting, *finding.mixed]}


def cited_pmids(response: QueryResponse) -> set[str]:
    return {c.pmid for c in response.citations}


def cites_both_sides(question: EvalQuestion, response: QueryResponse) -> bool:
    cited = cited_pmids(response)
    return bool(cited & set(question.side_a_pmids)) and bool(cited & set(question.side_b_pmids))


def share(flags: Iterable[bool]) -> float | None:
    values = list(flags)
    return sum(values) / len(values) if values else None


def mean(values: Iterable[float | None]) -> float | None:
    present = [v for v in values if v is not None and not np.isnan(v)]
    return float(np.mean(present)) if present else None


def percentile(values: Sequence[float], q: float) -> float | None:
    return float(np.percentile(values, q)) if values else None
