import math
from collections.abc import Mapping, Sequence
from pathlib import Path

import numpy as np
import pytest

from backend.config import (
    ConceptOverrides,
    NormalizationConfig,
    OverrideMerge,
    load_concept_overrides,
    load_normalization_config,
)
from backend.graph.normalize import (
    ConceptRef,
    ConceptResolver,
    EmbeddingCache,
    content_words,
    is_abbreviation,
    is_inactive_comparator,
    name_forms,
    normalize_concepts,
    text_concept,
)
from tests.factories import make_entity

RULES = NormalizationConfig(
    abbreviation_threshold=0.85,
    filler_words=[
        "serum",
        "level",
        "concentration",
        "score",
        "rate",
        "risk",
        "group",
        "of",
        "the",
        "treatment",
        "therapy",
    ],
    inactive_comparators=["placebo", "control", "baseline", "usual care", "untreated"],
    inactive_prefixes=["no", "without", "non", "sham"],
    comparator_qualifiers=["women", "pcos", "and", "or"],
    generic_labels=["combination", "combined", "treatment group", "experimental group"],
)
FILLER = frozenset(RULES.filler_words)
NO_OVERRIDES = ConceptOverrides()

INS = make_entity("3630", ["insulin"], type="Gene", concept_name="INS")
INSULIN = make_entity("MESH:D007328", ["insulin"], concept_name="Insulin")
SHBG = make_entity("6462", ["SHBG"], type="Gene", concept_name="SHBG")
PCOS = make_entity(
    "MESH:D011085", ["PCOS"], type="Disease", concept_name="Polycystic Ovary Syndrome"
)
OBESITY = make_entity("MESH:D009765", ["obese"], type="Disease", concept_name="Obesity")
METFORMIN = make_entity("MESH:D008687", ["metformin"], concept_name="Metformin")
SPIRONOLACTONE = make_entity("MESH:D013148", ["spironolactone"], concept_name="Spironolactone")
WOMEN = make_entity("9606", ["women"], type="Species", concept_name="Homo sapiens")


def resolve(text: str, *entities: object, combination_is_text: bool = False) -> str:
    resolver = ConceptResolver(list(entities), FILLER)  # type: ignore[arg-type]
    return resolver.resolve(text, combination_is_text=combination_is_text).key


def test_a_substance_prefers_its_chemical_over_the_gene() -> None:
    assert resolve("fasting insulin levels", INS, INSULIN) == "ent:Chemical:MESH:D007328"


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("serum insulin levels", "ent:Gene:3630"),
        ("Insulin", "ent:Gene:3630"),
        ("insulin sensitivity", "txt:insulin sensitivity"),
        ("insulin sensitizers", "txt:insulin sensitizers"),
        (
            "Serum insulin, hs-CRP and HOMA-IR levels",
            "txt:serum insulin, hs-crp and homa-ir levels",
        ),
    ],
)
def test_a_gene_stands_only_when_filler_follows_its_mention(text: str, expected: str) -> None:
    assert resolve(text, INS) == expected


def test_bracketed_text_after_a_gene_mention_is_ignored() -> None:
    assert resolve("SHBG (nmol/L) level", SHBG) == "ent:Gene:6462"


def test_negated_mentions_do_not_link() -> None:
    assert resolve("OB-non-PCOS", PCOS) == "txt:ob-non-pcos"
    assert resolve("non-obese, PCOS", PCOS, OBESITY) == "ent:Disease:MESH:D011085"


def test_combination_subjects_become_text_concepts() -> None:
    text = "spironolactone plus metformin"

    assert resolve(text, METFORMIN, SPIRONOLACTONE, combination_is_text=True) == f"txt:{text}"
    assert resolve("metformin+OC", METFORMIN, combination_is_text=True) == "txt:metformin+oc"
    assert resolve(text, METFORMIN, SPIRONOLACTONE).startswith("ent:Chemical:")


def test_a_dose_list_in_brackets_is_not_a_combination() -> None:
    text = "metformin treatment (500, 1000, and 1500 mg/day)"

    assert resolve(text, METFORMIN, combination_is_text=True) == "ent:Chemical:MESH:D008687"


def label_key(text: str, pmid: str = "7") -> str:
    resolver = ConceptResolver([METFORMIN], FILLER, pmid=pmid, generic_labels=RULES.generic_labels)
    return resolver.resolve(text, combination_is_text=True).key


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Combined", "txt:7:combined"),
        ("Combined groups", "txt:7:combined groups"),
        ("the combination", "txt:7:the combination"),
        ("combination therapy", "txt:7:combination therapy"),
        ("treatment group", "txt:7:treatment group"),
        ("Experimental group", "txt:7:experimental group"),
    ],
)
def test_generic_arm_labels_belong_to_their_paper(text: str, expected: str) -> None:
    assert label_key(text) == expected


def test_listed_text_concepts_are_never_linked() -> None:
    smoke = make_entity(
        "MESH:D015208",
        ["smoking", "Smoking"],
        type="Disease",
        concept_name="Smoke Inhalation Injury",
    )
    resolver = ConceptResolver([smoke], FILLER, text_concepts=["smoking"])

    assert resolver.resolve("Smoking").key == "txt:smoking"
    assert resolver.resolve("smoking").key == "txt:smoking"
    assert resolver.resolve("smoking cessation").key == "ent:Disease:MESH:D015208"
    assert ConceptResolver([smoke], FILLER).resolve("smoking").key == "ent:Disease:MESH:D015208"


def test_named_combinations_are_not_generic_labels() -> None:
    assert label_key("metformin combination") == "txt:metformin combination"
    assert label_key("metformin") == "ent:Chemical:MESH:D008687"


def test_the_same_label_in_two_papers_never_merges() -> None:
    first = ConceptResolver([], FILLER, pmid="1", generic_labels=RULES.generic_labels)
    second = ConceptResolver([], FILLER, pmid="2", generic_labels=RULES.generic_labels)
    concepts = [first.resolve("Combined"), second.resolve("Combined"), second.resolve("combined")]

    result = normalize_concepts(concepts, {}, {}, no_embeddings, RULES, NO_OVERRIDES)

    assert [c.key for c in concepts] == ["txt:1:combined", "txt:2:combined", "txt:2:combined"]
    assert result.merges == []


def test_species_never_link() -> None:
    assert resolve("women", WOMEN) == "txt:women"


@pytest.mark.parametrize(
    "comparator",
    [
        None,
        "",
        "placebo",
        "Placebo group",
        "the PCOS control group",
        "controls",
        "baseline levels",
        "usual care",
        "untreated-PCOS women",
        "no calcitriol",
        "non-LNG-IUS group",
        "baseline or placebo",
        "sham acupuncture",
    ],
)
def test_inactive_comparators(comparator: str | None) -> None:
    assert is_inactive_comparator(comparator, RULES)


@pytest.mark.parametrize(
    "comparator", ["OCPs", "metformin alone", "control diet", "lifestyle and placebo", "Group B"]
)
def test_active_comparators(comparator: str) -> None:
    assert not is_inactive_comparator(comparator, RULES)


@pytest.mark.parametrize(
    ("short", "long"),
    [
        ("HOMA-IR", "homeostatic model assessment of insulin resistance"),
        ("PCOS", "polycystic ovary syndrome"),
        ("LH", "luteinizing hormone"),
        ("HDL", "high density lipoprotein cholesterol"),
    ],
)
def test_abbreviations(short: str, long: str) -> None:
    assert is_abbreviation(short, long)


@pytest.mark.parametrize(
    ("short", "long"),
    [
        ("TO", "these disorders"),
        ("LDL", "high density lipoprotein"),
        ("OC", "OCP treatment"),
        ("LH FSH", "luteinizing hormone follicle stimulating hormone"),
        ("L", "luteinizing hormone"),
    ],
)
def test_not_abbreviations(short: str, long: str) -> None:
    assert not is_abbreviation(short, long)


def test_a_parenthetical_abbreviation_stands_only_for_the_whole_phrase_before_it() -> None:
    assert "LH level" in name_forms("luteinizing hormone (LH) level")
    assert "BMI" not in name_forms("male body mass index (BMI)")
    assert "male body mass index" in name_forms("male body mass index (BMI)")


def test_content_words() -> None:
    assert content_words("Serum LH levels", FILLER) == content_words("LH", FILLER)
    assert content_words("rates of live birth", FILLER) == content_words("live birth rate", FILLER)
    assert content_words("HADS-A", FILLER) != content_words("HADS-T", FILLER)


def unit(angle: float) -> np.ndarray:
    return np.array([math.cos(angle), math.sin(angle)])


def fixed_embeddings(vectors: Mapping[str, np.ndarray]):
    calls: list[Sequence[str]] = []

    def embed(names: Sequence[str]) -> dict[str, np.ndarray]:
        calls.append(list(names))
        return {name: vectors.get(name, unit(1.0)) for name in names}

    embed.calls = calls  # type: ignore[attr-defined]
    return embed


def no_embeddings(names: Sequence[str]) -> dict[str, np.ndarray]:
    raise AssertionError(f"unexpected embedding request: {names}")


def texts(*names: str) -> list[ConceptRef]:
    return [text_concept(name) for name in names]


def entity_ref(entity: object) -> ConceptRef:
    from backend.graph.normalize import entity_concept

    return entity_concept(entity)  # type: ignore[arg-type]


def groups(result: object) -> list[set[str]]:
    canonical: dict[str, str] = result.canonical  # type: ignore[attr-defined]
    by_canonical: dict[str, set[str]] = {}
    for key, chosen in canonical.items():
        by_canonical.setdefault(chosen, set()).add(key)
    return sorted((g for g in by_canonical.values() if len(g) > 1), key=sorted)


def test_names_with_the_same_content_words_merge_without_embeddings() -> None:
    concepts = texts("LH level", "LH levels", "serum LH", "live birth rate", "rates of live birth")

    result = normalize_concepts(concepts, {}, {}, no_embeddings, RULES, NO_OVERRIDES)

    assert groups(result) == [
        {"txt:lh level", "txt:lh levels", "txt:serum lh"},
        {"txt:live birth rate", "txt:rates of live birth"},
    ]
    assert all(m.source == "auto" for m in result.merges)


def test_different_measures_never_merge() -> None:
    concepts = texts(
        "insulin",
        "insulin resistance",
        "serum insulin levels",
        "high-density lipoprotein",
        "low-density lipoprotein",
        "male body mass index (BMI)",
        "BMI",
        "HADS-A",
        "HADS-T",
    )

    result = normalize_concepts(concepts, {}, {}, fixed_embeddings({}), RULES, NO_OVERRIDES)

    assert groups(result) == [{"txt:insulin", "txt:serum insulin levels"}]


@pytest.mark.parametrize(("angle", "merged"), [(0.3, True), (0.7, False)])
def test_abbreviations_merge_only_above_the_threshold(angle: float, merged: bool) -> None:
    # cos(0.3) = 0.955 and cos(0.7) = 0.765, either side of the 0.85 threshold.
    embed = fixed_embeddings({"LDL": unit(0.0), "low-density lipoprotein": unit(angle)})

    result = normalize_concepts(
        texts("LDL", "low-density lipoprotein"), {}, {}, embed, RULES, NO_OVERRIDES
    )

    assert (result.of("txt:ldl") == result.of("txt:low-density lipoprotein")) is merged
    assert embed.calls == [["LDL", "low-density lipoprotein"]]  # type: ignore[attr-defined]


def test_a_link_never_pulls_in_a_concept_that_clashes_with_the_group() -> None:
    # "LDL" abbreviates "low density lipoprotein cholesterol", but that name clashes with
    # "low-density lipoprotein (LDL)", already in the group.
    concepts = texts("LDL", "low-density lipoprotein (LDL)", "low-density lipoprotein cholesterol")
    embed = fixed_embeddings({})

    result = normalize_concepts(concepts, {}, {}, embed, RULES, NO_OVERRIDES)

    assert groups(result) == [{"txt:ldl", "txt:low-density lipoprotein (ldl)"}]


def test_text_merges_into_an_entity_found_by_its_mentions() -> None:
    concepts = [entity_ref(PCOS), *texts("PCOS", "PCOS risk")]
    mentions = {"ent:Disease:MESH:D011085": {"PCOS", "polycystic ovary syndrome"}}

    result = normalize_concepts(concepts, {}, mentions, fixed_embeddings({}), RULES, NO_OVERRIDES)

    assert result.of("txt:pcos") == "ent:Disease:MESH:D011085"
    assert result.of("txt:pcos risk") == "ent:Disease:MESH:D011085"


def test_loose_mentions_do_not_pull_text_into_an_entity() -> None:
    weight_loss = ConceptRef("ent:Disease:MESH:D015431", "Weight Loss", "Disease", "MESH:D015431")
    lh = ConceptRef("ent:Chemical:MESH:D007986", "Luteinizing Hormone", "Chemical", "MESH:D007986")
    mentions = {weight_loss.key: {"weight", "weight loss"}, lh.key: {"LH", "luteinizing"}}

    result = normalize_concepts(
        [weight_loss, lh, *texts("weight", "LH levels", "luteinizing")],
        {},
        mentions,
        fixed_embeddings({}),
        RULES,
        NO_OVERRIDES,
    )

    assert result.of("txt:weight") == "txt:weight"
    assert result.of("txt:lh levels") == lh.key
    assert result.of("txt:luteinizing") == "txt:luteinizing"


def test_two_entities_never_merge_automatically() -> None:
    concepts = [entity_ref(INS), entity_ref(INSULIN), *texts("insulin")]

    result = normalize_concepts(concepts, {}, {}, fixed_embeddings({}), RULES, NO_OVERRIDES)

    assert result.of("ent:Gene:3630") == "ent:Gene:3630"
    assert result.of("ent:Chemical:MESH:D007328") == "ent:Chemical:MESH:D007328"


def test_compound_names_and_variants_never_merge() -> None:
    variant = ConceptRef("ent:Variant:rs1", "rs1 allele", "Variant", "rs1")
    concepts = [*texts("LH and FSH", "FSH and LH", "rs1 alleles"), variant]

    result = normalize_concepts(concepts, {}, {}, fixed_embeddings({}), RULES, NO_OVERRIDES)

    assert groups(result) == []


def test_the_most_used_text_concept_is_canonical() -> None:
    usage = {"txt:ovulation rate": 1, "txt:ovulation rates": 5}

    result = normalize_concepts(
        texts("ovulation rate", "ovulation rates"), usage, {}, no_embeddings, RULES, NO_OVERRIDES
    )

    assert result.of("txt:ovulation rate") == "txt:ovulation rates"


def test_override_merges_win_and_others_can_join_them() -> None:
    concepts = [entity_ref(INS), entity_ref(INSULIN), *texts("insulin", "serum insulin")]
    mentions = {"ent:Gene:3630": {"insulin"}, "ent:Chemical:MESH:D007328": {"insulin"}}
    overrides = ConceptOverrides(
        merges=[
            OverrideMerge(
                canonical="ent:Chemical:MESH:D007328", name="Insulin", members=["ent:Gene:3630"]
            )
        ]
    )

    result = normalize_concepts(concepts, {}, mentions, fixed_embeddings({}), RULES, overrides)

    assert {result.of(c.key) for c in concepts} == {"ent:Chemical:MESH:D007328"}
    assert result.source("ent:Gene:3630") == "override"
    assert result.source("txt:insulin") == "auto"
    assert result.source("ent:Chemical:MESH:D007328") is None


def test_an_override_member_brings_its_whole_group() -> None:
    # The British spelling joins the entity first and clashes with "luteinizing hormone", so
    # the rules alone keep two groups, as in the real data.
    lh = ConceptRef("ent:Chemical:MESH:D007986", "Luteinizing Hormone", "Chemical", "MESH:D007986")
    concepts = [
        lh,
        *texts("luteinising hormone (LH)", "luteinizing hormone", "luteinizing hormone levels"),
    ]
    mentions = {lh.key: {"LH"}}
    overrides = ConceptOverrides(
        merges=[OverrideMerge(canonical=lh.key, name="LH", members=["txt:luteinizing hormone"])]
    )

    plain = normalize_concepts(concepts, {}, mentions, fixed_embeddings({}), RULES, NO_OVERRIDES)
    result = normalize_concepts(concepts, {}, mentions, fixed_embeddings({}), RULES, overrides)

    assert plain.of("txt:luteinizing hormone levels") == "txt:luteinizing hormone"
    assert plain.of("txt:luteinising hormone (lh)") == lh.key
    assert {result.of(c.key) for c in concepts} == {lh.key}
    assert result.source("txt:luteinizing hormone levels") == "override"
    assert result.source("txt:luteinising hormone (lh)") == "auto"


def test_an_override_that_joins_separated_concepts_is_an_error() -> None:
    overrides = ConceptOverrides(
        merges=[OverrideMerge(canonical="txt:ldl-c", name="LDL-C", members=["txt:ldl"])],
        separations=[("txt:ldl-c", "txt:serum ldl")],
    )

    with pytest.raises(ValueError, match="separated"):
        normalize_concepts(
            texts("LDL-C", "LDL", "serum LDL"), {}, {}, no_embeddings, RULES, overrides
        )


def test_override_separations_block_automatic_merges() -> None:
    overrides = ConceptOverrides(separations=[("txt:insulin", "txt:serum insulin")])

    result = normalize_concepts(
        texts("insulin", "serum insulin"), {}, {}, no_embeddings, RULES, overrides
    )

    assert groups(result) == []


def test_an_override_canonical_missing_from_the_data_is_added() -> None:
    overrides = ConceptOverrides(
        merges=[
            OverrideMerge(
                canonical="ent:Chemical:MESH:D007328", name="Insulin", members=["ent:Gene:3630"]
            )
        ]
    )

    result = normalize_concepts([entity_ref(INS)], {}, {}, no_embeddings, RULES, overrides)

    assert result.added == [
        ConceptRef("ent:Chemical:MESH:D007328", "Insulin", "Chemical", "MESH:D007328")
    ]
    assert result.of("ent:Gene:3630") == "ent:Chemical:MESH:D007328"


class CountingEncoder:
    def __init__(self) -> None:
        self.batches: list[list[str]] = []

    def encode_queries(self, queries: Sequence[str]) -> np.ndarray:
        self.batches.append(list(queries))
        return np.array([[3.0, 4.0] for _ in queries])


def test_embedding_cache_encodes_each_name_once(tmp_path: Path) -> None:
    encoder = CountingEncoder()
    path = tmp_path / "concept_embeddings.npz"

    first = EmbeddingCache(path, "model-a", lambda: encoder)(["b", "a"])
    second = EmbeddingCache(path, "model-a", lambda: encoder)(["a", "c"])
    EmbeddingCache(path, "model-b", lambda: encoder)(["a"])

    assert encoder.batches == [["a", "b"], ["c"], ["a"]]
    assert np.allclose(first["a"], [0.6, 0.8])
    assert set(second) == {"a", "c"}


TNF_ALPHA = "TNF-\u03b1"


def distinct_embeddings(names: Sequence[str]) -> dict[str, np.ndarray]:
    """Orthogonal vectors, so no abbreviation reaches the threshold on its own."""
    return {name: np.eye(len(names))[i] for i, name in enumerate(names)}


def same_embeddings(names: Sequence[str]) -> dict[str, np.ndarray]:
    return {name: np.array([1.0, 0.0]) for name in names}


def test_reviewed_merges_join_abbreviations_spellings_and_tagged_genes() -> None:
    abortion = ConceptRef(
        "ent:Disease:MESH:D000022", "Abortion Spontaneous", "Disease", "MESH:D000022"
    )
    tnf = ConceptRef("ent:Gene:7124", "TNF", "Gene", "7124")
    concepts = [
        abortion,
        tnf,
        *texts(
            "BMI", "body mass index", "free androgen index", "FAI", "miscarriage rate", TNF_ALPHA
        ),
    ]

    result = normalize_concepts(
        concepts, {}, {}, distinct_embeddings, load_normalization_config(), load_concept_overrides()
    )

    assert result.of("txt:body mass index") == "txt:bmi"
    assert result.of("txt:fai") == "txt:free androgen index"
    assert result.of("txt:miscarriage rate") == abortion.key
    assert result.of(tnf.key) == f"txt:{TNF_ALPHA.lower()}"
    assert result.source("txt:fai") == "override"


def test_rodent_genes_stay_apart_from_the_human_concept() -> None:
    human = ConceptRef("ent:Gene:268", "AMH", "Gene", "268")
    rat = ConceptRef("ent:Gene:25378", "Amh", "Gene", "25378")
    concepts = [human, rat, *texts("anti-Müllerian hormone")]

    result = normalize_concepts(
        concepts, {}, {}, distinct_embeddings, load_normalization_config(), load_concept_overrides()
    )

    assert result.of("txt:anti-müllerian hormone") == human.key
    assert result.of(rat.key) == rat.key


def test_an_abbreviation_with_two_meanings_never_chains_them() -> None:
    # Even when every name looks alike, BMI stays body mass index and FET stays apart from
    # fresh embryo transfer.
    concepts = texts(
        "BMI",
        "body mass index",
        "behavioral modification intervention",
        "FET",
        "fresh embryo transfer",
    )

    result = normalize_concepts(
        concepts, {}, {}, same_embeddings, load_normalization_config(), load_concept_overrides()
    )

    assert result.of("txt:body mass index") == "txt:bmi"
    assert result.of("txt:behavioral modification intervention") != "txt:bmi"
    assert result.of("txt:fresh embryo transfer") != result.of("txt:fet")
