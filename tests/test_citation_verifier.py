import pytest

from backend.config import Settings
from backend.pipelines.citations import VERIFIER_PREFIX, source_texts, verify_citations
from backend.pipelines.graph_rag import finding_out
from backend.pipelines.schemas import QueryResponse
from backend.pipelines.vector_rag import VectorRAGPipeline, build_vector_pipeline
from tests.test_graph_rag import MET_IR
from tests.test_vector_rag import PROMPT, FakeLLM, FakeRetriever, chunk, make_pipeline

SOURCES = [
    chunk("111", 1, text="Metformin lowered fasting insulin by 2.5 units in 120 women with PCOS."),
    chunk("222", 2, text="Letrozole raised live birth rates compared with clomiphene."),
]


def respond(answer: str, **fields: object) -> QueryResponse:
    pipeline, _ = make_pipeline(FakeLLM("x"))
    response = pipeline.run("q", "pcos")
    return response.model_copy(update={"answer": answer, "sources": SOURCES, **fields})


def test_a_sentence_backed_by_its_source_passes() -> None:
    answer = "Metformin lowered fasting insulin by 2.50 units in 120 women [PMID:111]."
    assert verify_citations(respond(answer)) == []


def test_a_number_missing_from_the_cited_source_is_flagged() -> None:
    warnings = verify_citations(
        respond("Metformin lowered fasting insulin by 4.1 units [PMID:111].")
    )
    assert warnings == [f"{VERIFIER_PREFIX}: PMID 111: 4.1 not in the source"]


def test_years_and_single_digits_are_not_checked() -> None:
    answer = "In 2019, metformin lowered fasting insulin in type 2 diabetes [PMID:111]."
    assert verify_citations(respond(answer)) == []


def test_a_sentence_about_another_paper_is_flagged() -> None:
    warnings = verify_citations(respond("Letrozole raised live birth rates [PMID:111]."))
    assert warnings == [f"{VERIFIER_PREFIX}: PMID 111: little shared wording"]


def test_abstentions_are_not_checked() -> None:
    response = respond("Letrozole raised birth rates [PMID:111].", insufficient_evidence=True)
    assert verify_citations(response) == []


def test_graph_findings_count_as_source_text() -> None:
    response = respond(
        "The evidence graph grades this finding Conflicting, with 62% agreement [PMID:444].",
        findings=[finding_out(MET_IR)],
    )
    assert "evidence graph grades this finding Conflicting" in source_texts(response)["444"]
    assert verify_citations(response) == []


def test_the_pipeline_adds_warnings_only_with_the_verifier() -> None:
    llm = FakeLLM("Letrozole raised live birth rates by 45 percent [PMID:111].")
    retriever = FakeRetriever([chunk("111", 1, text="Metformin lowered fasting insulin.")])
    on = VectorRAGPipeline(
        retriever=retriever,
        llm=llm,
        prompt=PROMPT,
        citation_verifier=True,
    )
    off = VectorRAGPipeline(retriever=retriever, llm=llm, prompt=PROMPT)
    assert any(w.startswith(VERIFIER_PREFIX) for w in on.run("q", "pcos").warnings)
    assert not any(w.startswith(VERIFIER_PREFIX) for w in off.run("q", "pcos").warnings)


def test_the_setting_turns_the_verifier_on(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("backend.pipelines.vector_rag.build_retriever", lambda s: None)
    monkeypatch.setattr("backend.pipelines.vector_rag.LLMClient", lambda s: None)
    base = {"_env_file": None, "neo4j_password": "x"}
    assert not build_vector_pipeline(Settings(**base, citation_verifier="off")).citation_verifier
    assert build_vector_pipeline(Settings(**base)).citation_verifier
