import logging
from pathlib import Path

import pytest

from backend.config import load_evidence_weights
from ingestion.pubmed_parser import (
    OTHER_STUDY_TYPE,
    AbstractSection,
    Author,
    MeshHeading,
    Paper,
    ParsedBatch,
    classify_study_type,
    parse_articles,
    strip_emails,
)

FIXTURE = Path(__file__).parent / "fixtures" / "pubmed_sample.xml"
WEIGHTS = load_evidence_weights()
TIERS = {"1001": 1, "1002": 3, "1003": 3, "1004": 3}


@pytest.fixture(scope="module")
def batch() -> ParsedBatch:
    return parse_articles(FIXTURE.read_bytes(), condition="pcos", tiers=TIERS, weights=WEIGHTS)


@pytest.fixture(scope="module")
def papers(batch: ParsedBatch) -> dict[str, Paper]:
    return {paper.pmid: paper for paper in batch.papers}


def test_parses_articles_in_order_and_skips_books(batch: ParsedBatch) -> None:
    assert [paper.pmid for paper in batch.papers] == ["1001", "1002", "1003", "1004"]
    assert batch.book_pmids == ["1005"]


def test_book_records_are_logged(caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.INFO)

    parse_articles(FIXTURE.read_bytes(), condition="pcos", tiers=TIERS, weights=WEIGHTS)

    assert "skipping book record PMID 1005" in caplog.text


def test_title_keeps_inline_tag_text(papers: dict[str, Paper]) -> None:
    assert papers["1001"].title == (
        "Effect of myo-inositol on HbA1c and insulin resistance in PCOS†: a meta-analysis."
    )


def test_structured_abstract(papers: dict[str, Paper]) -> None:
    paper = papers["1001"]

    assert paper.abstract_sections == [
        AbstractSection(
            label="BACKGROUND", text="Polycystic ovary syndrome affects women of reproductive age."
        ),
        AbstractSection(label="OBJECTIVE", text="To assess myo-inositol."),
        AbstractSection(
            label="FINDINGS", text="HbA1c fell by ≥0.5% in β-cell responders (Müller criteria)."
        ),
        AbstractSection(label="CONCLUSIONS", text="Benefit is likely."),
    ]
    assert paper.abstract.splitlines() == [
        "BACKGROUND: Polycystic ovary syndrome affects women of reproductive age.",
        "OBJECTIVE: To assess myo-inositol.",
        "FINDINGS: HbA1c fell by ≥0.5% in β-cell responders (Müller criteria).",
        "CONCLUSIONS: Benefit is likely.",
    ]
    assert "Copyright" not in paper.abstract


def test_unstructured_abstract(papers: dict[str, Paper]) -> None:
    paper = papers["1002"]

    assert paper.abstract == "We followed 1,204 women for ten years."
    assert paper.abstract_sections == []


def test_missing_abstract_is_empty(papers: dict[str, Paper]) -> None:
    assert papers["1003"].abstract == ""
    assert papers["1003"].abstract_sections == []


@pytest.mark.parametrize(("pmid", "year"), [("1001", 2024), ("1002", 2019), ("1003", 2021)])
def test_year_from_pub_date_or_medline_date(papers: dict[str, Paper], pmid: str, year: int) -> None:
    assert papers[pmid].year == year


def test_identifiers(papers: dict[str, Paper]) -> None:
    assert papers["1001"].doi == "10.9999/articleid.1001"
    assert papers["1001"].pmcid == "PMC1001"
    assert papers["1002"].doi == "10.9999/elocation.1002"
    assert papers["1002"].pmcid is None
    assert papers["1003"].doi is None


def test_journal_and_language(papers: dict[str, Paper]) -> None:
    assert papers["1001"].journal == "Journal of Test Endocrinology"
    assert papers["1001"].language == "eng"
    assert papers["1003"].language == "fre"


def test_authors(papers: dict[str, Paper]) -> None:
    assert papers["1001"].authors == [
        Author(
            name="Anna Müller",
            affiliation="Department of Endocrinology, Test University, Berlin, Germany.",
        ),
        Author(name="CE Okafor", affiliation=None),
    ]
    assert papers["1002"].authors == [Author(name="PCOS Test Consortium")]
    assert papers["1003"].authors == []


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        (
            "School of Nursing, Tai'an, China. Electronic address: 18253037067@163.com.",
            "School of Nursing, Tai'an, China.",
        ),
        ("SINA Trust, Karachi, Pakistan. Hina.shf19@gmail.com.", "SINA Trust, Karachi, Pakistan."),
        (
            "Dept of Medicine, Oslo, Norway; a.b@uio.no; c-d@ous-hf.no",
            "Dept of Medicine, Oslo, Norway",
        ),
        ("Unit 3, Lyon, France (E-mail: x_y@chu-lyon.fr).", "Unit 3, Lyon, France."),
        ("Clinic, Lima, Peru. EMAIL: Z@Clinic.PE", "Clinic, Lima, Peru."),
        (
            "Department of Gynecology, Test University, Berlin.",
            "Department of Gynecology, Test University, Berlin.",
        ),
        ("someone@example.org", None),
        ("", None),
    ],
)
def test_strip_emails(text: str, expected: str | None) -> None:
    assert strip_emails(text) == expected


def test_affiliation_emails_are_removed() -> None:
    xml = b"""<PubmedArticleSet><PubmedArticle><MedlineCitation><PMID>8</PMID><Article>
<ArticleTitle>T</ArticleTitle><AuthorList><Author><LastName>Lee</LastName><ForeName>Min</ForeName>
<AffiliationInfo><Affiliation>Seoul National University, Seoul, Korea.
Electronic address: min.lee@snu.ac.kr.</Affiliation></AffiliationInfo></Author>
<Author><LastName>Kim</LastName><AffiliationInfo><Affiliation>kim@example.kr</Affiliation>
</AffiliationInfo></Author></AuthorList></Article></MedlineCitation></PubmedArticle>
</PubmedArticleSet>"""

    (paper,) = parse_articles(xml, condition="pcos", tiers={}, weights=WEIGHTS).papers

    assert [a.affiliation for a in paper.authors] == [
        "Seoul National University, Seoul, Korea.",
        None,
    ]


def test_mesh_major_from_descriptor_or_qualifier(papers: dict[str, Paper]) -> None:
    assert papers["1001"].mesh == [
        MeshHeading(ui="D011085", term="Polycystic Ovary Syndrome", major=True),
        MeshHeading(ui="D007294", term="Inositol", major=True),
        MeshHeading(ui="D006801", term="Humans", major=False),
    ]


def test_pub_types(papers: dict[str, Paper]) -> None:
    assert papers["1001"].pub_types == [
        "Journal Article",
        "Review",
        "Randomized Controlled Trial",
        "Meta-Analysis",
    ]


@pytest.mark.parametrize(
    ("pmid", "study_type", "weight"),
    [
        ("1001", "Meta-Analysis", 1.0),
        ("1002", "Cohort Studies", 0.5),
        ("1003", OTHER_STUDY_TYPE, 0.3),
        ("1004", "Review", 0.3),
    ],
)
def test_study_type_and_weight(
    papers: dict[str, Paper], pmid: str, study_type: str, weight: float
) -> None:
    assert papers[pmid].study_type == study_type
    assert papers[pmid].evidence_weight == weight


def test_review_with_cohort_mesh_is_review(papers: dict[str, Paper]) -> None:
    paper = papers["1004"]

    assert "Cohort Studies" in [m.term for m in paper.mesh]
    assert paper.study_type == "Review"


def test_tier_and_condition(papers: dict[str, Paper]) -> None:
    assert papers["1001"].tier == 1
    assert papers["1002"].tier == 3
    assert all(paper.condition == "pcos" for paper in papers.values())


def test_unknown_pmid_has_no_tier() -> None:
    batch = parse_articles(FIXTURE.read_bytes(), condition="pcos", tiers={}, weights=WEIGHTS)

    assert all(paper.tier is None for paper in batch.papers)


@pytest.mark.parametrize(
    ("pub_types", "mesh", "expected"),
    [
        (["Journal Article"], [], OTHER_STUDY_TYPE),
        (["Review", "Systematic Review"], [], "Systematic Review"),
        (["Case Reports", "Randomized Controlled Trial"], [], "Randomized Controlled Trial"),
        (["Observational Study"], ["Case-Control Studies"], "Observational Study"),
        (["Case Reports"], ["Cohort Studies"], "Case Reports"),
        (["Journal Article"], ["Case-Control Studies", "Cohort Studies"], "Cohort Studies"),
        (["Journal Article"], ["Case-Control Studies"], "Case-Control Studies"),
        (["Journal Article"], ["Meta-Analysis as Topic"], OTHER_STUDY_TYPE),
        (["Journal Article"], ["Review"], OTHER_STUDY_TYPE),
        (["Journal Article", "Network Meta-Analysis"], [], "Meta-Analysis"),
        (["Journal Article", "Equivalence Trial"], [], "Randomized Controlled Trial"),
        (["Journal Article", "Pragmatic Clinical Trial"], [], "Randomized Controlled Trial"),
        (["Network Meta-Analysis", "Systematic Review"], [], "Meta-Analysis"),
        (["Equivalence Trial", "Review"], ["Cohort Studies"], "Randomized Controlled Trial"),
    ],
)
def test_classify_study_type(pub_types: list[str], mesh: list[str], expected: str) -> None:
    assert classify_study_type(pub_types, mesh, WEIGHTS) == expected


def test_subtypes_keep_their_own_name_in_pub_types() -> None:
    xml = b"""<PubmedArticleSet><PubmedArticle><MedlineCitation><PMID>7</PMID><Article>
<ArticleTitle>T</ArticleTitle><PublicationTypeList>
<PublicationType>Journal Article</PublicationType>
<PublicationType>Network Meta-Analysis</PublicationType>
</PublicationTypeList></Article></MedlineCitation></PubmedArticle></PubmedArticleSet>"""

    (paper,) = parse_articles(xml, condition="pcos", tiers={}, weights=WEIGHTS).papers

    assert paper.pub_types == ["Journal Article", "Network Meta-Analysis"]
    assert paper.study_type == "Meta-Analysis"
    assert paper.evidence_weight == 1.0


def test_doctype_is_not_fetched(monkeypatch: pytest.MonkeyPatch) -> None:
    def no_network(*_: object, **__: object) -> None:
        raise AssertionError("network used")

    monkeypatch.setattr("socket.socket.connect", no_network)

    batch = parse_articles(FIXTURE.read_bytes(), condition="pcos", tiers=TIERS, weights=WEIGHTS)

    assert len(batch.papers) == 4


def test_entities_are_not_expanded() -> None:
    xml = b"""<?xml version="1.0"?>
<!DOCTYPE PubmedArticleSet [<!ENTITY secret SYSTEM "file:///etc/hosts">]>
<PubmedArticleSet><PubmedArticle><MedlineCitation><PMID>1</PMID><Article>
<ArticleTitle>Title &secret;</ArticleTitle></Article></MedlineCitation></PubmedArticle>
</PubmedArticleSet>"""

    batch = parse_articles(xml, condition="pcos", tiers={}, weights=WEIGHTS)

    assert "localhost" not in batch.papers[0].title
