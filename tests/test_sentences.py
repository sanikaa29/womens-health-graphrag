import pytest

from ingestion.sentences import (
    AbstractPart,
    abstract_parts,
    abstract_sentences,
    sentence_spans,
    split_sentences,
)
from tests.factories import make_paper


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        (
            "HOMA-IR fell from 3.45 to 2.10. Weight was unchanged.",
            ["HOMA-IR fell from 3.45 to 2.10.", "Weight was unchanged."],
        ),
        (
            "Insulin fell (P < 0.05). Testosterone did not (P = .21). Both were measured.",
            ["Insulin fell (P < 0.05).", "Testosterone did not (P = .21).", "Both were measured."],
        ),
        (
            "Metformin vs. placebo improved ovulation. Letrozole vs. Clomiphene was compared.",
            [
                "Metformin vs. placebo improved ovulation.",
                "Letrozole vs. Clomiphene was compared.",
            ],
        ),
        (
            "Lifestyle factors, e.g. Diet and exercise, matter. Sleep, i.e., Duration, too.",
            ["Lifestyle factors, e.g. Diet and exercise, matter.", "Sleep, i.e., Duration, too."],
        ),
        (
            "As Smith et al. Reported, risk doubled. Results were consistent.",
            ["As Smith et al. Reported, risk doubled.", "Results were consistent."],
        ),
        (
            "The odds ratio was 1.52 (95% CI 1.10-2.10). Heterogeneity was low (I2 = 12%).",
            ["The odds ratio was 1.52 (95% CI 1.10-2.10).", "Heterogeneity was low (I2 = 12%)."],
        ),
        (
            "See Fig. 2 for details. Is metformin effective? Yes! It is.",
            ["See Fig. 2 for details.", "Is metformin effective?", "Yes!", "It is."],
        ),
        (
            'Patients said "it helped." Others disagreed.',
            ['Patients said "it helped."', "Others disagreed."],
        ),
        (
            "Levels rose (see above.) Then they fell.",
            ["Levels rose (see above.)", "Then they fell."],
        ),
    ],
)
def test_scientific_text(text: str, expected: list[str]) -> None:
    assert split_sentences(text) == expected


def test_degrees_of_freedom_stay_inside_the_sentence() -> None:
    first = "DCI improved oocyte quality (chi2 = 7.347, d.f. = 1, p = .00672)."

    assert split_sentences(f"{first} It was safe.") == [first, "It was safe."]


def test_lowercase_continuation_is_not_a_boundary() -> None:
    assert split_sentences("Rates were 5 vs. 7 per cent. and were similar.") == [
        "Rates were 5 vs. 7 per cent. and were similar."
    ]


def test_mixed_case_terms_can_start_a_sentence() -> None:
    assert split_sentences("Ovaries were collected. mRNA levels rose. hsCRP did not.") == [
        "Ovaries were collected.",
        "mRNA levels rose.",
        "hsCRP did not.",
    ]


def test_all_caps_terms_are_not_abbreviations() -> None:
    assert split_sentences(
        "We assessed the late MR. Women had MS. Levels of NO. Were low. Ref. 4 agrees."
    ) == [
        "We assessed the late MR.",
        "Women had MS.",
        "Levels of NO.",
        "Were low.",
        "Ref. 4 agrees.",
    ]


def test_sentences_joined_without_a_space() -> None:
    assert split_sentences("Weight loss was 5%.The rest dropped out.Results varied.") == [
        "Weight loss was 5%.",
        "The rest dropped out.",
        "Results varied.",
    ]


def test_dots_inside_tokens_are_kept() -> None:
    assert split_sentences("E.coli grew in 0.5% of samples from osf.io. Nothing else.") == [
        "E.coli grew in 0.5% of samples from osf.io.",
        "Nothing else.",
    ]


def test_line_breaks_always_split() -> None:
    assert split_sentences("First line without a stop\nSecond line.") == [
        "First line without a stop",
        "Second line.",
    ]


@pytest.mark.parametrize("text", ["", "   ", "\n\n"])
def test_blank_text_has_no_sentences(text: str) -> None:
    assert split_sentences(text) == []


def test_spans_are_trimmed_slices_within_bounds() -> None:
    text = "XX  First one.   Second one.  YY"
    spans = sentence_spans(text, 2, len(text) - 2)
    assert [text[start:end] for start, end in spans] == ["First one.", "Second one."]


def test_parts_of_a_structured_abstract() -> None:
    paper = make_paper(sections=[("BACKGROUND", "Why."), (None, "Unlabelled."), ("RESULTS", "R.")])
    parts = abstract_parts(paper)
    assert [part.label for part in parts] == ["BACKGROUND", None, "RESULTS"]
    assert [paper.abstract[part.start : part.end] for part in parts] == [
        "Why.",
        "Unlabelled.",
        "R.",
    ]


def test_unstructured_abstract_is_one_part() -> None:
    paper = make_paper(abstract="Plain text.\nSecond paragraph.")
    assert abstract_parts(paper) == [AbstractPart(None, 0, len(paper.abstract))]


def test_parts_fall_back_to_whole_abstract_when_sections_do_not_line_up() -> None:
    paper = make_paper(sections=[("METHODS", "Trial.")])
    paper.abstract = "Something else entirely."
    assert abstract_parts(paper) == [AbstractPart(None, 0, len(paper.abstract))]


def test_abstract_sentences() -> None:
    paper = make_paper(
        "42",
        sections=[
            ("OBJECTIVE", "To test metformin."),
            ("RESULTS", "HOMA-IR fell (P < 0.05). BMI vs. baseline was unchanged."),
        ],
    )
    sentences = abstract_sentences(paper)

    assert [(s.sentence_id, s.section, s.position) for s in sentences] == [
        ("42:s0", "OBJECTIVE", 0),
        ("42:s1", "RESULTS", 1),
        ("42:s2", "RESULTS", 2),
    ]
    assert [s.text for s in sentences] == [
        "To test metformin.",
        "HOMA-IR fell (P < 0.05).",
        "BMI vs. baseline was unchanged.",
    ]
    for sentence in sentences:
        assert sentence.pmid == "42"
        assert paper.abstract[sentence.start_char : sentence.end_char] == sentence.text


def test_section_labels_are_not_part_of_sentences() -> None:
    paper = make_paper(sections=[("CONCLUSIONS", "Metformin helps.")])
    assert [s.text for s in abstract_sentences(paper)] == ["Metformin helps."]


def test_unstructured_sentences_have_no_section() -> None:
    paper = make_paper(abstract="One. Two.")
    sentences = abstract_sentences(paper)
    assert [(s.text, s.section) for s in sentences] == [("One.", None), ("Two.", None)]
