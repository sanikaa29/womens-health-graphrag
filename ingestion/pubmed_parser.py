import logging
import re
from collections.abc import Iterable, Mapping

from lxml import etree
from pydantic import BaseModel

logger = logging.getLogger(__name__)

OTHER_STUDY_TYPE = "Other"
# These designs are MeSH headings rather than publication types, so they are only
# consulted when no publication type matches.
MESH_STUDY_DESIGNS = frozenset({"Cohort Studies", "Case-Control Studies"})
# PubMed indexes these subtypes under a parent type: a [pt] search for the parent also
# finds them, so they are classified as the parent.
PUBLICATION_SUBTYPES = {
    "Network Meta-Analysis": "Meta-Analysis",
    "Equivalence Trial": "Randomized Controlled Trial",
    "Pragmatic Clinical Trial": "Randomized Controlled Trial",
}
UNASSIGNED_CATEGORY = "UNASSIGNED"
YEAR = re.compile(r"\b(\d{4})\b")
EMAIL = re.compile(
    r"(?:\b(?:electronic address|e-?mail(?: address)?)\s*:\s*)?"
    r"[\w.%+-]+@[\w-]+(?:\.[\w-]+)+",
    re.IGNORECASE,
)
SPACE_BEFORE_PUNCTUATION = re.compile(r"\s+([.,;:])")
REPEATED_PUNCTUATION = re.compile(r"([.,;:])(?:\s*[.,;:])+")
EMPTY_PARENTHESES = re.compile(r"\(\s*\)")

_PARSER = etree.XMLParser(resolve_entities=False, no_network=True, load_dtd=False)


class AbstractSection(BaseModel):
    label: str | None
    text: str


class Author(BaseModel):
    name: str
    affiliation: str | None = None


class MeshHeading(BaseModel):
    ui: str
    term: str
    major: bool


class Paper(BaseModel):
    pmid: str
    title: str
    abstract: str
    abstract_sections: list[AbstractSection]
    year: int | None
    journal: str | None
    doi: str | None
    pmcid: str | None
    language: str | None
    authors: list[Author]
    mesh: list[MeshHeading]
    pub_types: list[str]
    study_type: str
    evidence_weight: float
    tier: int | None
    condition: str


class ParsedBatch(BaseModel):
    papers: list[Paper]
    book_pmids: list[str]


def clean_text(element: etree._Element | None) -> str:
    """Text of an element including inline markup such as <i> or <sup>, whitespace collapsed."""
    if element is None:
        return ""
    return " ".join("".join(element.itertext()).split())


def _optional_text(element: etree._Element | None) -> str | None:
    return clean_text(element) or None


def strip_emails(text: str) -> str | None:
    """Remove email addresses, and labels such as "Electronic address:", from text."""
    cleaned = EMAIL.sub("", text)
    if cleaned == text:
        return text or None
    cleaned = EMPTY_PARENTHESES.sub("", cleaned)
    cleaned = SPACE_BEFORE_PUNCTUATION.sub(r"\1", cleaned)
    cleaned = REPEATED_PUNCTUATION.sub(r"\1", cleaned)
    cleaned = " ".join(cleaned.split()).strip(" ,;:")
    return cleaned or None


def classify_study_type(
    pub_types: Iterable[str], mesh_terms: Iterable[str], weights: Mapping[str, float]
) -> str:
    """Strongest study type, in the priority order of evidence_weights.yaml."""
    ranked = [name for name in weights if name != "default"]
    pub_type_set = {PUBLICATION_SUBTYPES.get(name, name) for name in pub_types}
    for name in ranked:
        if name in pub_type_set:
            return name
    mesh_set = set(mesh_terms)
    for name in ranked:
        if name in MESH_STUDY_DESIGNS and name in mesh_set:
            return name
    return OTHER_STUDY_TYPE


def _section_label(element: etree._Element) -> str | None:
    category = element.get("NlmCategory")
    if category and category != UNASSIGNED_CATEGORY:
        return category
    return element.get("Label") or None


def _parse_abstract(article: etree._Element) -> tuple[str, list[AbstractSection]]:
    sections = [
        AbstractSection(label=_section_label(node), text=clean_text(node))
        for node in article.iterfind("Abstract/AbstractText")
    ]
    sections = [section for section in sections if section.text]
    if not any(section.label for section in sections):
        return "\n".join(section.text for section in sections), []
    abstract = "\n".join(
        f"{section.label}: {section.text}" if section.label else section.text
        for section in sections
    )
    return abstract, sections


def _parse_year(article: etree._Element) -> int | None:
    pub_date = article.find("Journal/JournalIssue/PubDate")
    if pub_date is None:
        return None
    year = pub_date.findtext("Year")
    if year and year.strip().isdigit():
        return int(year)
    match = YEAR.search(pub_date.findtext("MedlineDate") or "")
    return int(match.group(1)) if match else None


def _parse_authors(article: etree._Element) -> list[Author]:
    authors = []
    for node in article.iterfind("AuthorList/Author"):
        collective = clean_text(node.find("CollectiveName"))
        if collective:
            name = collective
        else:
            given = clean_text(node.find("ForeName")) or clean_text(node.find("Initials"))
            name = f"{given} {clean_text(node.find('LastName'))}".strip()
        if name:
            affiliation = strip_emails(clean_text(node.find("AffiliationInfo/Affiliation")))
            authors.append(Author(name=name, affiliation=affiliation))
    return authors


def _parse_mesh(citation: etree._Element) -> list[MeshHeading]:
    headings = []
    for node in citation.iterfind("MeshHeadingList/MeshHeading"):
        descriptor = node.find("DescriptorName")
        if descriptor is None:
            continue
        # PubMed marks a heading as a major topic when the descriptor or any of its
        # qualifiers is major.
        major = descriptor.get("MajorTopicYN") == "Y" or any(
            qualifier.get("MajorTopicYN") == "Y" for qualifier in node.iterfind("QualifierName")
        )
        headings.append(
            MeshHeading(ui=descriptor.get("UI", ""), term=clean_text(descriptor), major=major)
        )
    return headings


def _article_id(record: etree._Element, id_type: str) -> str | None:
    for node in record.iterfind("PubmedData/ArticleIdList/ArticleId"):
        if node.get("IdType") == id_type:
            return _optional_text(node)
    return None


def _parse_doi(record: etree._Element, article: etree._Element) -> str | None:
    doi = _article_id(record, "doi")
    if doi:
        return doi
    for node in article.iterfind("ELocationID"):
        if node.get("EIdType") == "doi":
            return _optional_text(node)
    return None


def parse_article(
    record: etree._Element,
    *,
    condition: str,
    tiers: Mapping[str, int],
    weights: Mapping[str, float],
) -> Paper:
    citation = record.find("MedlineCitation")
    if citation is None:
        raise ValueError("PubmedArticle without MedlineCitation")
    article = citation.find("Article")
    if article is None:
        raise ValueError("PubmedArticle without Article")

    pmid = clean_text(citation.find("PMID"))
    abstract, sections = _parse_abstract(article)
    mesh = _parse_mesh(citation)
    pub_types = [
        text
        for text in (clean_text(n) for n in article.iterfind("PublicationTypeList/PublicationType"))
        if text
    ]
    study_type = classify_study_type(pub_types, (m.term for m in mesh), weights)

    return Paper(
        pmid=pmid,
        title=clean_text(article.find("ArticleTitle")),
        abstract=abstract,
        abstract_sections=sections,
        year=_parse_year(article),
        journal=_optional_text(article.find("Journal/Title")),
        doi=_parse_doi(record, article),
        pmcid=_article_id(record, "pmc"),
        language=_optional_text(article.find("Language")),
        authors=_parse_authors(article),
        mesh=mesh,
        pub_types=pub_types,
        study_type=study_type,
        evidence_weight=weights.get(study_type, weights["default"]),
        tier=tiers.get(pmid),
        condition=condition,
    )


def parse_articles(
    xml: bytes,
    *,
    condition: str,
    tiers: Mapping[str, int],
    weights: Mapping[str, float],
) -> ParsedBatch:
    root = etree.fromstring(xml, _PARSER)
    papers: list[Paper] = []
    book_pmids: list[str] = []
    for record in root:
        if record.tag == "PubmedArticle":
            papers.append(parse_article(record, condition=condition, tiers=tiers, weights=weights))
        elif record.tag == "PubmedBookArticle":
            pmid = clean_text(record.find("BookDocument/PMID"))
            logger.info("skipping book record PMID %s", pmid)
            book_pmids.append(pmid)
    return ParsedBatch(papers=papers, book_pmids=book_pmids)
