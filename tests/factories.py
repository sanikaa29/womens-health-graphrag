from collections.abc import Sequence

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
