import pytest

from backend.graph.keys import entity_key, finding_key, normalize_text, polarity, text_key


def test_entity_keys_include_the_type() -> None:
    assert entity_key("Gene", "10") == "ent:Gene:10"
    assert entity_key("Chemical", "MESH:D008687") == "ent:Chemical:MESH:D008687"
    assert entity_key("Gene", "10") != entity_key("Chromosome", "10")


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Metformin", "metformin"),
        ("  Fasting   blood\nglucose ", "fasting blood glucose"),
        ('"PCOS"', "pcos"),
        ("HOMA-IR,", "homa-ir"),
        ("fibulin-1 levels;", "fibulin-1 levels"),
        ("(serum testosterone)", "serum testosterone"),
        ("Antral follicle count (AFC).", "antral follicle count (afc)"),
        ("IL-6", "il-6"),
        ("17-OHP", "17-ohp"),
        ("\u201cquality of life\u201d", "quality of life"),
        ("BMI \u2013", "bmi"),
    ],
)
def test_normalize_text(text: str, expected: str) -> None:
    assert normalize_text(text) == expected


def test_text_key() -> None:
    assert text_key(" Body Mass Index. ") == "txt:body mass index"
    assert text_key("body mass index") == text_key("BODY  MASS INDEX")


def test_text_that_is_only_punctuation_keeps_its_own_key() -> None:
    assert text_key("[...]") == "txt:[...]"
    assert text_key("-") != text_key("?")


@pytest.mark.parametrize(
    ("direction", "expected"),
    [
        ("improves", 1),
        ("increased_risk", 1),
        ("worsens", -1),
        ("decreased_risk", -1),
        ("no_difference", 0),
        ("no_association", 0),
    ],
)
def test_polarity(direction: str, expected: int) -> None:
    assert polarity(direction) == expected  # type: ignore[arg-type]


def test_treatment_effect_findings_are_directional() -> None:
    forward = finding_key("treatment_effect", "ent:Chemical:metformin", "txt:homa-ir")
    backward = finding_key("treatment_effect", "txt:homa-ir", "ent:Chemical:metformin")

    assert forward == "tx:ent:Chemical:metformin>txt:homa-ir"
    assert forward != backward


def test_association_findings_are_unordered() -> None:
    pcos, fibulin = "ent:Disease:MESH:D011085", "txt:fibulin-1 levels"

    assert finding_key("association", pcos, fibulin) == finding_key("association", fibulin, pcos)
    assert finding_key("association", pcos, fibulin) == f"as:{pcos}|{fibulin}"


def test_claim_types_never_share_a_finding_key() -> None:
    a, b = "txt:a", "txt:b"

    assert finding_key("association", a, b) != finding_key("treatment_effect", a, b)


def test_an_active_comparator_makes_its_own_treatment_finding() -> None:
    metformin, hirsutism, ocp = "ent:Chemical:metformin", "ent:Disease:hirsutism", "txt:ocp"

    plain = finding_key("treatment_effect", metformin, hirsutism)
    versus = finding_key("treatment_effect", metformin, hirsutism, ocp)

    assert versus == f"tx:{metformin}>{hirsutism}|vs:{ocp}"
    assert versus != plain
    assert finding_key("treatment_effect", metformin, hirsutism, None) == plain


def test_associations_ignore_the_comparator() -> None:
    a, b = "ent:Disease:pcos", "txt:bmi"

    assert finding_key("association", a, b, "txt:controls") == finding_key("association", a, b)
