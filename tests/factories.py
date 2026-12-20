from collections.abc import Sequence

from backend.retrieval.records import Sentence, StoredEntity, StoredPaper
from ingestion.pubmed_parser import AbstractSection, Author, MeshHeading, Paper


def make_paper(
    pmid: str = "1001",
    *,
    title: str = "Metformin in PCOS",
    abstract: str | None = None,
    sections: Sequence[tuple[str | None, str]] = (),
) -> Paper:
    """Builds a paper whose abstract is either plain text or joined from (label, text) sections,
    the way the PubMed parser joins them."""
    abstract_sections = [AbstractSection(label=label, text=text) for label, text in sections]
    if abstract is None:
        abstract = "\n".join(
            f"{section.label}: {section.text}" if section.label else section.text
            for section in abstract_sections
        )
    return Paper(
        pmid=pmid,
        title=title,
        abstract=abstract,
        abstract_sections=abstract_sections,
        year=2024,
        journal="Journal of Testing",
        doi=f"10.1000/{pmid}",
        pmcid=None,
        language="eng",
        authors=[Author(name="Ada Lovelace", affiliation="Somewhere")],
        mesh=[MeshHeading(ui="D011085", term="Polycystic Ovary Syndrome", major=True)],
        pub_types=["Journal Article", "Randomized Controlled Trial"],
        study_type="RCT",
        evidence_weight=0.8,
        tier=2,
        condition="pcos",
    )


def make_stored_paper(
    pmid: str = "1001", *, title: str = "Metformin in PCOS", study_type: str = "RCT"
) -> StoredPaper:
    return StoredPaper(
        pmid=pmid,
        title=title,
        abstract="",
        year=2024,
        journal="Journal of Testing",
        doi=None,
        pmcid=None,
        language="eng",
        authors=[],
        mesh=[],
        pub_types=[],
        study_type=study_type,
        evidence_weight=0.8,
        tier=2,
        condition="pcos",
    )


def make_sentences(pmid: str, items: Sequence[tuple[str | None, str]]) -> list[Sentence]:
    """Sentences from (section label, text) pairs, numbered in order."""
    sentences: list[Sentence] = []
    offset = 0
    for position, (section, text) in enumerate(items):
        sentences.append(
            Sentence(
                sentence_id=f"{pmid}:s{position}",
                pmid=pmid,
                section=section,
                position=position,
                start_char=offset,
                end_char=offset + len(text),
                text=text,
            )
        )
        offset += len(text) + 1
    return sentences


def make_entity(
    identifier: str,
    mentions: Sequence[str],
    *,
    pmid: str = "1001",
    type: str = "Chemical",
    concept_name: str | None = None,
    count: int = 1,
) -> StoredEntity:
    return StoredEntity(
        pmid=pmid,
        identifier=identifier,
        type=type,
        name=mentions[0],
        concept_name=concept_name,
        mentions=list(mentions),
        count=count,
        in_title=False,
    )
