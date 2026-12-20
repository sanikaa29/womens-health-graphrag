import pytest

from backend.claims.selection import (
    format_paper,
    is_findings_label,
    is_structured,
    select_sentences,
)
from tests.factories import make_sentences, make_stored_paper


@pytest.mark.parametrize(
    "label",
    [
        "RESULTS",
        "Results",
        "RESULT(S)",
        "MAIN RESULTS",
        "MAIN RESULTS AND THE ROLE OF CHANCE",
        "FINDINGS",
        "CONCLUSIONS",
        "CONCLUSION(S)",
        "AUTHORS' CONCLUSIONS",
        "CONCLUSIONS AND RELEVANCE",
        "METHODS AND RESULTS",
        "SUMMARY ANSWER",
        "OUTCOMES",
        "DATA SYNTHESIS",
        "INTERPRETATION",
    ],
)
def test_findings_labels(label: str) -> None:
    assert is_findings_label(label)


@pytest.mark.parametrize(
    "label",
    [
        "BACKGROUND",
        "OBJECTIVE",
        "METHODS",
        "MAIN OUTCOME MEASURE(S)",
        "MAIN OUTCOMES AND MEASURES",
        "SYNTHESIS METHODS",
        "DATA EXTRACTION AND SYNTHESIS",
        "WIDER IMPLICATIONS OF THE FINDINGS",
        "STUDY FUNDING/COMPETING INTEREST(S)",
    ],
)
def test_other_labels(label: str) -> None:
    assert not is_findings_label(label)


def test_structured_abstract_sends_results_and_conclusions() -> None:
    sentences = make_sentences(
        "1",
        [
            ("BACKGROUND", "PCOS is common."),
            ("METHODS", "We randomized 100 women."),
            ("RESULTS", "Metformin lowered insulin."),
            ("RESULTS", "Weight did not change."),
            ("CONCLUSIONS", "Metformin improves insulin resistance."),
            ("TRIAL REGISTRATION", "NCT000."),
        ],
    )

    selected = select_sentences(sentences)

    assert [s.sentence_id for s in selected] == ["1:s2", "1:s3", "1:s4"]


def test_findings_section_variants_count_as_results() -> None:
    sentences = make_sentences(
        "1",
        [("STUDY QUESTION", "Does it work?"), ("MAIN RESULTS AND THE ROLE OF CHANCE", "It did.")],
    )

    assert [s.text for s in select_sentences(sentences)] == ["It did."]


def test_unstructured_abstract_sends_every_sentence() -> None:
    sentences = make_sentences("1", [(None, "PCOS is common."), (None, "Metformin helped.")])

    assert not is_structured(sentences)
    assert select_sentences(sentences) == sentences


def test_generic_labels_do_not_make_an_abstract_structured() -> None:
    sentences = make_sentences("1", [("UNLABELLED", "PCOS is common."), (None, "It helped.")])

    assert not is_structured(sentences)
    assert select_sentences(sentences) == sentences


def test_structured_abstract_without_findings_sends_every_sentence() -> None:
    sentences = make_sentences(
        "1", [("AREAS COVERED", "This review covers diet."), ("EXPERT OPINION", "Diet matters.")]
    )

    assert is_structured(sentences)
    assert select_sentences(sentences) == sentences


def test_format_paper_numbers_sentences_with_their_ids() -> None:
    paper = make_stored_paper("1", title="Metformin in PCOS", study_type="Meta-Analysis")
    sentences = make_sentences("1", [("RESULTS", "Metformin lowered insulin.")])

    text = format_paper(paper, sentences)

    assert text.splitlines() == [
        "Title: Metformin in PCOS",
        "Study type: Meta-Analysis",
        "",
        "Sentences:",
        "[1:s0] Metformin lowered insulin.",
    ]
