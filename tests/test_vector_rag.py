import itertools
import sqlite3
from typing import Any

import pytest

from backend.llm import LLMResult
from backend.pipelines.schemas import DISCLAIMER, QueryResponse
from backend.pipelines.vector_rag import (
    ABSTENTION_ANSWER,
    LLM_ABSTENTION,
    TRUNCATED_WARNING,
    VectorRAGPipeline,
    build_prompt,
    check_citations,
    uncited_sentences,
)
from backend.prompts.loader import Prompt
from backend.retrieval.retriever import (
    RetrievalFilters,
    RetrievalResult,
    RetrievalTimings,
    RetrievedChunk,
    RetrieverError,
    RetrieverModels,
)
from backend.retrieval.vector_index import VectorIndexError

PROMPT = Prompt(name="answer", version="v9", text="SYSTEM RULES")
TIMINGS = RetrievalTimings(
    encode_ms=5, vector_search_ms=200, chunk_lookup_ms=3, rerank_ms=1500, total_ms=1710
)


def chunk(pmid: str, rank: int, *, low: bool = False, **fields: Any) -> RetrievedChunk:
    values: dict[str, Any] = {
        "chunk_id": f"{pmid}:abstract:0",
        "pmid": pmid,
        "title": f"Title {pmid}",
        "year": 2020,
        "journal": f"Journal {pmid}",
        "study_type": "Meta-Analysis",
        "evidence_weight": 1.0,
        "section": "abstract",
        "text": f"Findings of {pmid}.",
        "vector_score": 60.0,
        "rerank_score": 10.0 - rank,
        "rank": rank,
        "low_relevance": low,
    }
    values.update(fields)
    return RetrievedChunk(**values)


CHUNKS = [chunk("111", 1), chunk("222", 2, study_type="RCT", year=None), chunk("333", 3, low=True)]


class FakeRetriever:
    def __init__(self, chunks: list[RetrievedChunk], insufficient: bool = False) -> None:
        self.chunks = chunks
        self.insufficient = insufficient
        self.models = RetrieverModels(query_encoder="test/query@q1", reranker="test/cross@c1")
        self.models_loaded = False
        self.calls: list[dict[str, Any]] = []
        self.store_error: Exception | None = None
        self.index_error: Exception | None = None
        self.closed = False

    def retrieve(self, question: str, condition: str, **kwargs: Any) -> RetrievalResult:
        self.calls.append({"question": question, "condition": condition, **kwargs})
        return RetrievalResult(
            question=question.strip(),
            condition=condition,
            chunks=self.chunks,
            candidates=50,
            reranked=True,
            min_score=2.0,
            insufficient_evidence=self.insufficient,
            reranker_revision="c1",
            timings=TIMINGS,
        )

    def warm_up(self) -> None:
        self.models_loaded = True

    def check_store(self, condition: str) -> int:
        if self.store_error:
            raise self.store_error
        return 1890

    def check_index(self, condition: str) -> int:
        if self.index_error:
            raise self.index_error
        return 3498

    def close(self) -> None:
        self.closed = True


class FakeLLM:
    model = "test-llm"

    def __init__(self, text: str, finish_reason: str = "STOP") -> None:
        self.text = text
        self.finish_reason = finish_reason
        self.calls: list[tuple[str, str]] = []

    def generate(self, system: str, prompt: str) -> LLMResult:
        self.calls.append((system, prompt))
        return LLMResult(
            text=self.text,
            input_tokens=2000,
            output_tokens=250,
            model=self.model,
            latency_ms=900,
            finish_reason=self.finish_reason,
            cost_usd=0.0012,
        )


def make_pipeline(
    llm: FakeLLM, retriever: FakeRetriever | None = None
) -> tuple[VectorRAGPipeline, FakeRetriever]:
    retriever = retriever or FakeRetriever(CHUNKS)
    ticks = itertools.chain([0.0, 1.75, 3.0], itertools.repeat(3.0))
    pipeline = VectorRAGPipeline(
        retriever=retriever, llm=llm, prompt=PROMPT, clock=lambda: next(ticks)
    )
    return pipeline, retriever


GOOD_ANSWER = (
    "Metformin lowered insulin resistance in a meta-analysis of trials [PMID:111]. "
    "A smaller trial reported a similar effect on fasting insulin [PMID:222].\n"
    "The sources disagree on the size of the effect."
)


def test_insufficient_evidence_abstains_without_calling_the_llm() -> None:
    llm = FakeLLM(GOOD_ANSWER)
    pipeline, _ = make_pipeline(llm, FakeRetriever(CHUNKS, insufficient=True))

    response = pipeline.run("What causes migraine?", "pcos")

    assert llm.calls == []
    assert response.answer == ABSTENTION_ANSWER
    assert response.insufficient_evidence
    assert response.citations == []
    assert response.usage.input_tokens == response.usage.output_tokens == 0
    assert response.finish_reason is None
    assert response.sources == CHUNKS


def test_complete_response() -> None:
    pipeline, retriever = make_pipeline(FakeLLM(GOOD_ANSWER))
    filters = RetrievalFilters(year_from=2015)

    response = pipeline.run(
        "  Does metformin help?  ", "pcos", top_n=5, filters=filters, trace_id="t-1"
    )

    assert isinstance(response, QueryResponse)
    assert retriever.calls[0]["top_n"] == 5
    assert retriever.calls[0]["filters"] == filters
    assert response.trace_id == "t-1"
    assert response.pipeline == "vector"
    assert (response.question, response.condition) == ("Does metformin help?", "pcos")
    assert response.answer == GOOD_ANSWER
    assert not response.insufficient_evidence
    assert response.warnings == []
    assert response.disclaimer == DISCLAIMER == "Research summary, not medical advice."
    assert response.sources == CHUNKS
    assert [c.pmid for c in response.citations] == ["111", "222"]
    first = response.citations[0]
    assert (first.title, first.year, first.study_type, first.journal) == (
        "Title 111",
        2020,
        "Meta-Analysis",
        "Journal 111",
    )
    assert first.url == "https://pubmed.ncbi.nlm.nih.gov/111/"
    assert response.timings.retrieval_ms == pytest.approx(1750)
    assert response.timings.generation_ms == pytest.approx(1250)
    assert response.timings.total_ms == pytest.approx(3000)
    assert response.timings.retrieval == TIMINGS
    assert response.usage.model_dump() == {
        "input_tokens": 2000,
        "output_tokens": 250,
        "cost_usd": 0.0012,
    }
    assert response.finish_reason == "STOP"
    assert response.prompt_version == "answer_v9"
    assert response.models.model_dump() == {
        "query_encoder": "test/query@q1",
        "reranker": "test/cross@c1",
        "llm": "test-llm",
    }


def test_a_trace_id_is_made_when_none_is_given() -> None:
    pipeline, _ = make_pipeline(FakeLLM(GOOD_ANSWER))
    assert len(pipeline.run("Does metformin help?", "pcos").trace_id) == 32


def test_llm_sees_the_rules_and_only_relevant_numbered_sources() -> None:
    llm = FakeLLM(GOOD_ANSWER)
    pipeline, _ = make_pipeline(llm)

    pipeline.run("Does metformin help?", "pcos")

    [(system, prompt)] = llm.calls
    assert system == "SYSTEM RULES"
    assert prompt.startswith("Question: Does metformin help?\n\nSources:")
    assert (
        "Source 1\nPMID: 111\nYear: 2020\nStudy type: Meta-Analysis\nJournal: Journal 111\n"
        "Title: Title 111\nText: Findings of 111.\nCite as: [PMID:111]"
    ) in prompt
    assert "Source 2\nPMID: 222\nYear: unknown\nStudy type: RCT" in prompt
    assert "Cite as: [PMID:222]" in prompt
    assert "333" not in prompt


def test_citations_to_unknown_pmids_are_removed_with_a_warning() -> None:
    answer = (
        "Metformin lowered insulin resistance in a meta-analysis [PMID:111][PMID:99999999]. "
        "A low-relevance study also reported benefits for weight [PMID:333]."
    )
    pipeline, _ = make_pipeline(FakeLLM(answer))

    response = pipeline.run("Does metformin help?", "pcos")

    assert "99999999" not in response.answer
    assert "[PMID:333]" not in response.answer
    assert response.answer.startswith(
        "Metformin lowered insulin resistance in a meta-analysis [PMID:111]."
    )
    assert [c.pmid for c in response.citations] == ["111"]
    assert "Removed citation to PMID 99999999, which is not among the sources" in response.warnings
    assert "Removed citation to PMID 333, which is not among the sources" in response.warnings
    assert any(
        w.startswith('Sentence without a citation: "A low-relevance') for w in response.warnings
    )


def test_uncited_factual_sentences_are_flagged() -> None:
    answer = (
        "Metformin lowered insulin resistance in a meta-analysis [PMID:111]. "
        "Most women with PCOS also benefit from regular exercise programs. "
        "The sources do not report long-term outcomes for this treatment."
    )
    pipeline, _ = make_pipeline(FakeLLM(answer))

    response = pipeline.run("Does metformin help?", "pcos")

    assert response.warnings == [
        "Sentence without a citation: "
        '"Most women with PCOS also benefit from regular exercise programs."'
    ]


def test_long_uncited_sentences_are_shortened_in_warnings() -> None:
    sentence = "Insulin resistance " + "and related findings " * 10 + "were reported."
    response = make_pipeline(FakeLLM(sentence))[0].run("Does metformin help?", "pcos")
    [warning] = response.warnings
    assert warning.endswith('..."')
    assert len(warning) < len(sentence)


def test_truncated_answer_is_flagged() -> None:
    pipeline, _ = make_pipeline(FakeLLM(GOOD_ANSWER, finish_reason="MAX_TOKENS"))

    response = pipeline.run("Does metformin help?", "pcos")

    assert response.warnings[0] == TRUNCATED_WARNING == "Answer truncated at the token limit"
    assert response.finish_reason == "MAX_TOKENS"


def test_ollama_length_finish_is_flagged() -> None:
    response = make_pipeline(FakeLLM(GOOD_ANSWER, finish_reason="length"))[0].run("Q here?", "pcos")
    assert TRUNCATED_WARNING in response.warnings


def test_llm_abstention_is_insufficient_evidence() -> None:
    pipeline, _ = make_pipeline(FakeLLM(f'"{LLM_ABSTENTION}"'))

    response = pipeline.run("Does metformin cure PCOS?", "pcos")

    assert response.answer == LLM_ABSTENTION
    assert response.insufficient_evidence
    assert response.citations == []
    assert response.warnings == []
    assert response.usage.input_tokens == 2000


@pytest.mark.parametrize(
    ("answer", "expected", "cited", "warnings"),
    [
        ("Effect seen [PMID:111].", "Effect seen [PMID:111].", ["111"], []),
        ("Effect seen [PMID: 111, 222].", "Effect seen [PMID:111][PMID:222].", ["111", "222"], []),
        (
            "Effect seen [PMID:111; PMID:222].",
            "Effect seen [PMID:111][PMID:222].",
            ["111", "222"],
            [],
        ),
        ("Effect seen [pmid:222].", "Effect seen [PMID:222].", ["222"], []),
        (
            "Effect seen [DPID:111].",
            "Effect seen [PMID:111].",
            ["111"],
            ["Corrected citation label DPID to PMID"],
        ),
        (
            "Effect seen [PMID:5].",
            "Effect seen.",
            [],
            ["Removed citation to PMID 5, which is not among the sources"],
        ),
        ("See [Table: 1] and [note: two].", "See [Table: 1] and [note: two].", [], []),
        (
            "Effect seen [PMID:2.6479460][PMID:111].",
            "Effect seen [PMID:111].",
            ["111"],
            ["Removed citation to PMID 2.6479460, which is not among the sources"],
        ),
        (
            "Effect seen [PMID:3].",
            "Effect seen.",
            [],
            ["Removed citation to PMID 3, which is not among the sources"],
        ),
    ],
)
def test_check_citations(answer: str, expected: str, cited: list[str], warnings: list[str]) -> None:
    assert check_citations(answer, {"111", "222"}) == (expected, cited, warnings)


def test_cited_pmids_keep_their_first_order() -> None:
    _, cited, _ = check_citations("A [PMID:222]. B [PMID:111]. C [PMID:222].", {"111", "222"})
    assert cited == ["222", "111"]


def test_short_and_meta_sentences_are_not_flagged() -> None:
    assert (
        uncited_sentences("In short, it helps.\nThese sources cover only adults over time.") == []
    )


def test_build_prompt_numbers_sources() -> None:
    prompt = build_prompt("Q?", CHUNKS[:2])
    assert prompt.index("Source 1\nPMID: 111") < prompt.index("Source 2\nPMID: 222")


def test_unknown_journal_and_year_are_named() -> None:
    prompt = build_prompt("Q?", [chunk("444", 1, journal=None, year=None)])
    assert "Year: unknown\nStudy type: Meta-Analysis\nJournal: unknown" in prompt


def test_warm_up_close_and_health() -> None:
    pipeline, retriever = make_pipeline(FakeLLM(GOOD_ANSWER))
    assert [c.ok for c in pipeline.health("pcos")] == [True, True, False]

    pipeline.warm_up()
    checks = pipeline.health("pcos")

    assert [(c.name, c.ok) for c in checks] == [
        ("store", True),
        ("pinecone", True),
        ("models", True),
    ]
    assert checks[0].detail == "1,890 papers"
    assert checks[1].detail == "3,498 vectors"
    assert checks[2].detail == "loaded: test/query@q1, test/cross@c1"
    pipeline.close()
    assert retriever.closed


@pytest.mark.parametrize(
    ("store_error", "index_error", "failing"),
    [
        (RetrieverError("no chunk store for pcos"), None, "store"),
        (sqlite3.DatabaseError("file is not a database"), None, "store"),
        (None, VectorIndexError("Pinecone did not respond in time"), "pinecone"),
    ],
)
def test_health_reports_failures(
    store_error: Exception | None, index_error: Exception | None, failing: str
) -> None:
    retriever = FakeRetriever(CHUNKS)
    retriever.store_error, retriever.index_error = store_error, index_error
    pipeline, _ = make_pipeline(FakeLLM(GOOD_ANSWER), retriever)
    pipeline.warm_up()

    checks = {c.name: c for c in pipeline.health("pcos")}

    assert not checks[failing].ok
    assert checks[failing].detail == str(store_error or index_error)
    assert all(c.ok for name, c in checks.items() if name != failing)
