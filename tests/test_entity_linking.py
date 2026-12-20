import pytest

from backend.claims.linking import EntityLinker
from backend.claims.models import EntityLink
from backend.retrieval.records import StoredEntity
from tests.factories import make_entity

METFORMIN = make_entity("MESH:D008687", ["Metformin", "metformin"], concept_name="Metformin")
INSULIN_RESISTANCE = make_entity(
    "MESH:D007333", ["IR", "insulin resistance"], type="Disease", concept_name="Insulin Resistance"
)
INSULIN = make_entity("3630", ["insulin"], type="Gene", concept_name="INS", count=9)
IL6 = make_entity("3569", ["IL-6"], type="Gene", concept_name="IL6")
WOMEN = make_entity("9606", ["women", "patients"], type="Species", concept_name="9606")


DEFAULT_ENTITIES = (METFORMIN, INSULIN_RESISTANCE, INSULIN, IL6, WOMEN)


def link(text: str | None, *entities: StoredEntity) -> EntityLink | None:
    return EntityLinker(list(entities or DEFAULT_ENTITIES)).link(text)


def test_matches_a_mention_ignoring_case() -> None:
    assert link("METFORMIN 1500 mg") == EntityLink(
        identifier="MESH:D008687", concept_name="Metformin"
    )


@pytest.mark.parametrize("text", ["metformin", "the metformin group", "metformin-treated"])
def test_matches_whole_words(text: str) -> None:
    result = link(text)
    assert result is not None
    assert result.identifier == "MESH:D008687"


@pytest.mark.parametrize("text", ["IRS-1 expression", "fIRst", "insulinemia", "IL-60 levels"])
def test_does_not_match_inside_words(text: str) -> None:
    assert link(text) is None


def test_mentions_with_symbols_match() -> None:
    result = link("serum IL-6")
    assert result is not None
    assert result.identifier == "3569"


def test_longest_mention_wins() -> None:
    result = link("insulin resistance")
    assert result is not None
    assert result.identifier == "MESH:D007333"


def test_more_frequent_entity_wins_a_tie() -> None:
    rare = make_entity("A", ["glucose"], count=1)
    common = make_entity("B", ["Glucose"], count=5)

    result = link("fasting glucose", rare, common)

    assert result is not None
    assert result.identifier == "B"


def test_tie_on_length_and_count_is_stable() -> None:
    first = make_entity("A", ["glucose"])
    second = make_entity("B", ["glucose"])

    assert link("glucose", first, second) == link("glucose", second, first)


def test_species_are_not_linked() -> None:
    assert link("women with PCOS") is None


@pytest.mark.parametrize("text", [None, "", "ovulation rate"])
def test_no_match(text: str | None) -> None:
    assert link(text) is None


def test_entity_name_counts_as_a_mention() -> None:
    entity = make_entity("C", ["letrozole"]).model_copy(update={"mentions": []})

    result = link("letrozole", entity)

    assert result is not None
    assert result.identifier == "C"


def test_match_returns_the_entity_with_its_type() -> None:
    entity = EntityLinker(list(DEFAULT_ENTITIES)).match("insulin resistance")

    assert entity is not None
    assert (entity.type, entity.identifier) == ("Disease", "MESH:D007333")
