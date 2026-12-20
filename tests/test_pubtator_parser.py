import json
from pathlib import Path

import pytest

from ingestion.pubtator_parser import (
    Entity,
    PaperAnnotations,
    Relation,
    documents,
    parse_document,
    parse_export,
)

FIXTURE = Path(__file__).parent / "fixtures" / "pubtator_sample.json"


@pytest.fixture(scope="module")
def parsed() -> dict[str, PaperAnnotations]:
    return parse_export(FIXTURE.read_bytes())


def entity(paper: PaperAnnotations, entity_type: str, identifier: str) -> Entity:
    (match,) = [e for e in paper.entities if (e.type, e.identifier) == (entity_type, identifier)]
    return match


# Response shapes


def test_wrapper_object(parsed: dict[str, PaperAnnotations]) -> None:
    assert list(parsed) == ["2001", "2002", "2003"]


def test_plain_list_gives_same_result(parsed: dict[str, PaperAnnotations]) -> None:
    plain = json.dumps(json.loads(FIXTURE.read_text())["PubTator3"])

    assert parse_export(plain) == parsed


def test_bioc_collection_and_single_document() -> None:
    doc = json.loads(FIXTURE.read_text())["PubTator3"][2]

    assert len(documents({"source": "PubTator", "documents": [doc]})) == 1
    assert documents(doc) == [doc]


@pytest.mark.parametrize("payload", ['{"error": "x"}', '"text"', "42"])
def test_unrecognized_shape_raises(payload: str) -> None:
    with pytest.raises(ValueError, match="unrecognized PubTator3 response"):
        parse_export(payload)


def test_documents_keyed_by_pmid_in_any_order() -> None:
    docs = json.loads(FIXTURE.read_text())["PubTator3"]

    result = parse_export(json.dumps(list(reversed(docs))))

    assert set(result) == {"2001", "2002", "2003"}
    assert result["2003"].entities[0].identifier == "CVCL_0030"


# Entities


def test_grouped_by_type_and_identifier(parsed: dict[str, PaperAnnotations]) -> None:
    paper = parsed["2001"]

    assert [(e.type, e.identifier) for e in paper.entities] == [
        ("Chemical", "MESH:D008687"),
        ("Disease", "MESH:D011085"),
        ("Species", "9606"),
        ("Gene", "3630"),
        ("Gene", "9606"),
    ]


def test_same_number_for_gene_and_species_stays_separate(
    parsed: dict[str, PaperAnnotations],
) -> None:
    paper = parsed["2001"]

    assert entity(paper, "Species", "9606").name == "Women"
    assert entity(paper, "Gene", "9606").name == "HG1"


def test_name_mentions_and_count(parsed: dict[str, PaperAnnotations]) -> None:
    metformin = entity(parsed["2001"], "Chemical", "MESH:D008687")

    assert metformin.name == "Metformin"
    assert metformin.mentions == ["Metformin", "metformin", "Met"]
    assert metformin.count == 4
    assert metformin.concept_name == "Metformin"


def test_name_ties_go_to_first_mention(parsed: dict[str, PaperAnnotations]) -> None:
    pcos = entity(parsed["2001"], "Disease", "MESH:D011085")

    assert pcos.mentions == ["PCOS", "polycystic ovary syndrome"]
    assert pcos.name == "PCOS"
    assert pcos.concept_name == "Polycystic Ovary Syndrome"
    assert pcos.count == 2


def test_in_title(parsed: dict[str, PaperAnnotations]) -> None:
    paper = parsed["2001"]

    assert entity(paper, "Chemical", "MESH:D008687").in_title is True
    assert entity(paper, "Disease", "MESH:D011085").in_title is True
    assert entity(paper, "Gene", "3630").in_title is False


def test_types_kept_as_given(parsed: dict[str, PaperAnnotations]) -> None:
    assert {e.type for e in parsed["2003"].entities} == {"CellLine", "Disease"}


def test_missing_concept_name_is_none(parsed: dict[str, PaperAnnotations]) -> None:
    hirsutism = entity(parsed["2003"], "Disease", "MESH:D006628")

    assert hirsutism.concept_name is None
    assert hirsutism.name == "hirsutism"


def test_annotations_without_identifier_are_skipped_and_counted(
    parsed: dict[str, PaperAnnotations],
) -> None:
    paper = parsed["2001"]

    assert paper.skipped == 2
    identifiers = {e.identifier for e in paper.entities}
    assert "-" not in identifiers
    assert "" not in identifiers
    assert all("inositol" not in m for e in paper.entities for m in e.mentions)


def test_paper_without_annotations(parsed: dict[str, PaperAnnotations]) -> None:
    assert parsed["2002"] == PaperAnnotations(pmid="2002", entities=[], relations=[], skipped=0)


# Relations


def test_relations_as_given(parsed: dict[str, PaperAnnotations]) -> None:
    assert parsed["2001"].relations == [
        Relation(
            type="Negative_Correlation",
            entity1="MESH:D008687",
            entity2="MESH:D011085",
            score=0.9812,
        ),
        Relation(type="Association", entity1="3630", entity2="MESH:D011085", score=0.7),
        Relation(type="Drug_Interact", entity1="MESH:D008687", entity2="3630", score=None),
    ]


def test_relation_missing_an_identifier_is_dropped() -> None:
    doc = {
        "id": "1",
        "passages": [],
        "relations": [{"infons": {"type": "Association", "role1": {"identifier": "A"}}}],
    }

    assert parse_document(doc).relations == []


def test_relations_missing_key_is_empty(parsed: dict[str, PaperAnnotations]) -> None:
    assert parsed["2003"].relations == []
