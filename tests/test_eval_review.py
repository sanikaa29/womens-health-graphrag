from pathlib import Path

from backend.evaluation.judge import CitationVerdict, JudgeError
from backend.retrieval.chunk_store import ChunkStore, build_store
from backend.retrieval.retriever import RetrievalResult
from scripts.eval_review import review_markdown
from tests.eval_fakes import question
from tests.test_chunk_store import contents
from tests.test_vector_rag import TIMINGS, chunk


def fake_retrieve(text: str, condition: str) -> RetrievalResult:
    return RetrievalResult(
        question=text,
        condition=condition,
        chunks=[chunk("1", 1, low=True, rerank_score=1.5)],
        candidates=50,
        reranked=True,
        min_score=2.0,
        insufficient_evidence=True,
        reranker_revision="r",
        timings=TIMINGS,
    )


def test_the_review_sheet_shows_references_abstracts_and_coverage(tmp_path: Path) -> None:
    path = tmp_path / "store.sqlite"
    build_store(path, **contents())
    questions = [
        question(
            "q21",
            "contested",
            reference="It helps [PMID:1]. It does not [PMID:2].",
            key_pmids=["1", "2"],
            side_a_pmids=["1"],
            side_b_pmids=["2"],
        ),
        question("q36", "unanswerable"),
    ]

    with ChunkStore(path) as store:
        text = review_markdown(questions, store, fake_retrieve)

    assert "2 questions, 2 not yet reviewed." in text
    assert "1. It helps. (1)" in text
    assert "### PMID 1 (side A)" in text and "### PMID 2 (side B)" in text
    assert "Title 1 RCT, 2024." in text
    assert "- [ ] Side A and side B papers disagree as labelled" in text
    assert "- Papers mentioning glaucoma: 0" in text
    assert "- Retrieval: 0 papers above the threshold of 2, top re-rank score 1.50" in text
    assert "- [ ] The corpus does not cover this question" in text


def test_the_judge_check_marks_sentences_and_lists_flagged_ones_first(tmp_path: Path) -> None:
    path = tmp_path / "store.sqlite"
    build_store(path, **contents())
    questions = [
        question(
            "q01",
            "fact",
            reference="It helps [PMID:1]. It cures [PMID:2]. It is absent [PMID:99].",
            key_pmids=["1", "2", "99"],
        ),
        question("q36", "unanswerable"),
    ]
    seen: list[str] = []

    def check(sentence: str, papers: str) -> CitationVerdict:
        seen.append(papers)
        if "cures" in sentence:
            return CitationVerdict(supported=False, reason="The abstract reports no cure.")
        return CitationVerdict(supported=True, reason="Stated in the abstract.")

    with ChunkStore(path) as store:
        text = review_markdown(questions, store, None, check, "qwen3:8b")

    assert len(seen) == 2 and seen[0].startswith("PMID 1: Title 1\n")
    assert "qwen3:8b judged 3 cited reference sentences" in text and "flagged 2" in text
    flagged = text.index("## Sentences to check")
    assert text.index("- q01 sentence 2: It cures. Reason: The abstract reports no cure.") > flagged
    assert "- q01 sentence 3: It is absent. Reason: A cited paper is not in the corpus." in text
    assert text.index("## q01") > text.index("- q01 sentence 3")
    assert "1. It helps. (1)\n   - Judge, supported: Stated in the abstract." in text
    assert "   - Judge, check this: The abstract reports no cure." in text


def test_a_judge_failure_is_flagged_rather_than_raised(tmp_path: Path) -> None:
    path = tmp_path / "store.sqlite"
    build_store(path, **contents())
    questions = [question("q01", "fact", reference="It helps [PMID:1].", key_pmids=["1"])]

    def check(sentence: str, papers: str) -> CitationVerdict:
        raise JudgeError("bad JSON")

    with ChunkStore(path) as store:
        text = review_markdown(questions, store, None, check)

    assert "Judge, check this: The judge failed on this sentence." in text
