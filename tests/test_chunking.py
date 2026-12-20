from itertools import pairwise

import pytest

from backend.retrieval.records import Chunk
from ingestion.chunking import (
    MAX_TOKENS,
    ChunkTooLongError,
    chunk_paper,
    load_token_counter,
    section_slug,
)
from ingestion.pubmed_parser import Paper
from ingestion.sentences import abstract_sentences
from tests.factories import make_paper

SPECIAL_TOKENS = 3


def count_words(title: str, text: str) -> int:
    """Stands in for the tokenizer: one token per word plus [CLS] and two [SEP]."""
    return len(title.split()) + len(text.split()) + SPECIAL_TOKENS


def sentence(words: int) -> str:
    return " ".join(["Word"] + ["word"] * (words - 2) + ["word."])


def chunks_of(paper: Paper, max_tokens: int = MAX_TOKENS) -> list[Chunk]:
    return chunk_paper(paper, abstract_sentences(paper), count_words, max_tokens)


def assert_well_formed(paper: Paper, chunks: list[Chunk], max_tokens: int) -> None:
    sentences = abstract_sentences(paper)
    assert [chunk.position for chunk in chunks] == list(range(len(chunks)))
    for chunk in chunks:
        assert chunk.pmid == paper.pmid
        assert chunk.title == paper.title
        assert chunk.chunk_id == f"{paper.pmid}:{chunk.section}:{chunk.position}"
        assert chunk.token_count == count_words(paper.title, chunk.text) <= max_tokens
    assert chunks[0].first_sentence == 0
    assert chunks[-1].last_sentence == len(sentences) - 1
    for previous, current in pairwise(chunks):
        assert current.first_sentence in (previous.last_sentence, previous.last_sentence + 1)


@pytest.mark.parametrize(
    ("label", "slug"),
    [
        ("METHODS", "methods"),
        ("MAIN OUTCOME MEASURE(S)", "main_outcome_measure_s"),
        ("Authors' conclusions", "authors_conclusions"),
        (None, "abstract"),
        ("***", "abstract"),
    ],
)
def test_section_slug(label: str | None, slug: str) -> None:
    assert section_slug(label) == slug


def test_abstract_at_exactly_512_tokens_is_one_chunk() -> None:
    # 1 title word + 508 abstract words + 3 special tokens = 512
    paper = make_paper("7", title="Title", abstract=" ".join([sentence(127)] * 4))
    chunks = chunks_of(paper)

    assert len(chunks) == 1
    assert chunks[0].chunk_id == "7:abstract:0"
    assert chunks[0].token_count == 512
    assert chunks[0].text == paper.abstract
    assert (chunks[0].first_sentence, chunks[0].last_sentence) == (0, 3)


def test_abstract_at_513_tokens_is_split_by_sentences() -> None:
    paper = make_paper("7", title="Title", abstract=" ".join([sentence(127)] * 3 + [sentence(128)]))
    chunks = chunks_of(paper)

    assert [chunk.chunk_id for chunk in chunks] == ["7:abstract:0", "7:abstract:1"]
    assert [chunk.token_count for chunk in chunks] == [1 + 381 + 3, 1 + 128 + 3]
    assert [(c.first_sentence, c.last_sentence) for c in chunks] == [(0, 2), (3, 3)]
    assert_well_formed(paper, chunks, MAX_TOKENS)


def test_adjacent_sections_merge_while_they_fit() -> None:
    paper = make_paper(
        "9",
        title="T",
        sections=[
            ("BACKGROUND", sentence(10)),
            ("METHODS", sentence(10)),
            ("RESULTS", sentence(20)),
            ("CONCLUSIONS", sentence(5)),
        ],
    )
    # BACKGROUND + METHODS: 1 + 11 + 11 + 3 = 26; adding RESULTS would make 47
    chunks = chunks_of(paper, max_tokens=40)

    assert [chunk.chunk_id for chunk in chunks] == [
        "9:background+methods:0",
        "9:results+conclusions:1",
    ]
    assert chunks[0].text == f"BACKGROUND: {sentence(10)}\nMETHODS: {sentence(10)}"
    assert chunks[1].text == f"RESULTS: {sentence(20)}\nCONCLUSIONS: {sentence(5)}"
    assert all(chunk.text in paper.abstract for chunk in chunks)
    assert_well_formed(paper, chunks, 40)


def test_oversized_section_is_split_by_sentences_and_keeps_its_label() -> None:
    paper = make_paper(
        "9",
        title="T",
        sections=[
            ("BACKGROUND", sentence(5)),
            ("RESULTS", " ".join([sentence(10)] * 4)),
            ("CONCLUSIONS", sentence(5)),
        ],
    )
    chunks = chunks_of(paper, max_tokens=30)

    assert [chunk.chunk_id for chunk in chunks] == [
        "9:background:0",
        "9:results:1",
        "9:results:2",
        "9:conclusions:3",
    ]
    assert chunks[1].text == f"RESULTS: {sentence(10)} {sentence(10)}"
    assert chunks[2].text == f"RESULTS: {sentence(10)} {sentence(10)}"
    assert [(c.first_sentence, c.last_sentence) for c in chunks] == [(0, 0), (1, 2), (3, 4), (5, 5)]
    assert_well_formed(paper, chunks, 30)


def test_sentence_that_alone_is_too_long_is_split_between_words() -> None:
    paper = make_paper("5", title="T", abstract=f"{sentence(4)} {sentence(30)}")
    chunks = chunks_of(paper, max_tokens=14)

    assert [chunk.chunk_id for chunk in chunks] == [
        "5:abstract:0",
        "5:abstract:1",
        "5:abstract:2",
        "5:abstract:3",
    ]
    assert [len(chunk.text.split()) for chunk in chunks] == [4, 10, 10, 10]
    assert [(c.first_sentence, c.last_sentence) for c in chunks[1:]] == [(1, 1)] * 3
    assert " ".join(chunk.text for chunk in chunks[1:]) == sentence(30)
    assert_well_formed(paper, chunks, 14)


def test_single_structured_section_is_packed_by_sentences() -> None:
    paper = make_paper("3", title="T", sections=[("RESULTS", " ".join([sentence(8)] * 3))])
    chunks = chunks_of(paper, max_tokens=25)

    assert [chunk.chunk_id for chunk in chunks] == ["3:results:0", "3:results:1"]
    assert all(chunk.text.startswith("RESULTS: ") for chunk in chunks)


def test_unlabelled_section_in_a_structured_abstract() -> None:
    paper = make_paper("4", title="T", sections=[(None, sentence(10)), ("RESULTS", sentence(10))])
    chunks = chunks_of(paper, max_tokens=20)
    assert [chunk.chunk_id for chunk in chunks] == ["4:abstract:0", "4:results:1"]
    assert chunks[0].text == sentence(10)


def test_title_counts_towards_the_limit() -> None:
    abstract = " ".join([sentence(5)] * 2)
    short = make_paper(title="T", abstract=abstract)
    long = make_paper(title="A much longer title", abstract=abstract)
    assert len(chunks_of(short, max_tokens=14)) == 1
    assert len(chunks_of(long, max_tokens=14)) == 2


def test_chunk_that_cannot_fit_raises() -> None:
    paper = make_paper(title=" ".join(["long"] * 20), abstract=sentence(5))
    with pytest.raises(ChunkTooLongError, match="does not fit"):
        chunks_of(paper, max_tokens=10)


def test_many_layouts_stay_within_the_limit() -> None:
    sizes = [3, 7, 12, 25, 4, 18, 9]
    for max_tokens in (16, 24, 40, 64):
        structured = make_paper(
            title="T",
            sections=[
                (f"PART {i}", " ".join([sentence(n)] * (i + 1))) for i, n in enumerate(sizes)
            ],
        )
        plain = make_paper(title="T", abstract=" ".join(sentence(n) for n in sizes * 3))
        for paper in (structured, plain):
            assert_well_formed(paper, chunks_of(paper, max_tokens), max_tokens)


@pytest.mark.integration
def test_real_tokenizer_counts_a_title_abstract_pair() -> None:
    count = load_token_counter("ncbi/MedCPT-Article-Encoder")
    # "pcos" is one token; "metformin", "helps" and "." are three more
    assert count("PCOS", "Metformin helps.") == SPECIAL_TOKENS + 1 + 3
