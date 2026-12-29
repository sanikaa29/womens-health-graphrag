from backend.config import Settings
from backend.graph.queries import MatchedConcept
from backend.llm import LLMResult
from backend.pipelines.graph_rag import strong_findings
from backend.pipelines.vector_rag import (
    LLM_ABSTENTION,
    RETRIED_WARNING,
    VectorRAGPipeline,
    abstention_retry_prompt,
    citation_for,
    generate_answer,
    retry_note,
    strong_sources,
)
from backend.prompts.loader import Prompt
from tests.test_graph_rag import IR, METFORMIN, evidence, finding
from tests.test_vector_rag import PROMPT, FakeRetriever, chunk, make_pipeline

RETRY = Prompt(name="abstention_retry", version="v1", text="ANSWER FROM THE SOURCES")


class ScriptedLLM:
    model = "test-llm"

    def __init__(self, *texts: str) -> None:
        self.texts = list(texts)
        self.calls: list[str] = []

    def generate(self, system: str, prompt: str) -> LLMResult:
        self.calls.append(prompt)
        return LLMResult(
            text=self.texts[len(self.calls) - 1],
            input_tokens=100,
            output_tokens=10,
            model=self.model,
            latency_ms=1,
            finish_reason="STOP",
            cost_usd=0.001,
        )


def concept(key: str) -> MatchedConcept:
    return MatchedConcept(key, key, frozenset(), False, False)


def test_strong_sources_needs_three_chunks_well_above_the_threshold() -> None:
    high = [chunk(str(i), i, rerank_score=4.5) for i in range(1, 4)]
    assert strong_sources(high, min_score=2.0)
    assert not strong_sources(high[:2], min_score=2.0)
    assert not strong_sources([chunk("1", 1, rerank_score=3.0)] * 3, min_score=2.0)
    assert not strong_sources([chunk("1", 1, rerank_score=None)] * 3, min_score=2.0)


def test_strong_findings_needs_two_papers_linking_two_question_concepts() -> None:
    two = finding("f", [evidence("1", 1, "RCT"), evidence("2", 1, "RCT")])
    one = finding("g", [evidence("1", 1, "RCT")])
    assert strong_findings([two], [concept(METFORMIN), concept(IR)])
    assert not strong_findings([two], [concept(METFORMIN)])
    assert not strong_findings([one], [concept(METFORMIN), concept(IR)])


def test_retry_note_is_lazy_and_off_without_the_prompt() -> None:
    def fail() -> bool:
        raise AssertionError("evaluated")

    assert retry_note(None, fail) is None
    assert retry_note(RETRY, lambda: False) is None
    assert retry_note(RETRY, lambda: True) == "ANSWER FROM THE SOURCES"


def test_an_abstention_on_strong_evidence_is_retried_once() -> None:
    llm = ScriptedLLM(LLM_ABSTENTION, "Metformin helps [PMID:111].")
    sources = {"111": citation_for(chunk("111", 1))}
    generated = generate_answer(llm, "SYS", "PROMPT", sources, retry="NOTE")
    assert llm.calls == ["PROMPT", "PROMPT\n\nNOTE"]
    assert not generated.insufficient
    assert [c.pmid for c in generated.citations] == ["111"]
    assert RETRIED_WARNING in generated.warnings
    assert generated.usage.input_tokens == 200


def test_a_second_abstention_stands() -> None:
    llm = ScriptedLLM(LLM_ABSTENTION, LLM_ABSTENTION)
    generated = generate_answer(llm, "SYS", "PROMPT", {}, retry="NOTE")
    assert generated.insufficient
    assert len(llm.calls) == 2


def test_without_a_retry_note_one_call_is_made() -> None:
    llm = ScriptedLLM(LLM_ABSTENTION)
    generated = generate_answer(llm, "SYS", "PROMPT", {})
    assert generated.insufficient
    assert RETRIED_WARNING not in generated.warnings
    assert len(llm.calls) == 1


def test_the_vector_pipeline_retries_only_with_the_guard() -> None:
    llm = ScriptedLLM(LLM_ABSTENTION)
    pipeline, _ = make_pipeline(llm)  # type: ignore[arg-type]
    pipeline.run("Does metformin help?", "pcos")
    assert len(llm.calls) == 1


def test_the_vector_pipeline_retries_on_strong_sources_with_the_guard() -> None:
    llm = ScriptedLLM(LLM_ABSTENTION, "Metformin helps [PMID:1].")
    strong = [chunk(str(i), i, rerank_score=5.0) for i in range(1, 4)]
    pipeline = VectorRAGPipeline(
        retriever=FakeRetriever(strong),
        llm=llm,  # type: ignore[arg-type]
        prompt=PROMPT,
        abstention_retry=RETRY,
    )
    response = pipeline.run("Does metformin help?", "pcos")
    assert llm.calls[1].endswith("ANSWER FROM THE SOURCES")
    assert RETRIED_WARNING in response.warnings


def test_the_flag_loads_the_retry_prompt() -> None:
    off = Settings(_env_file=None, neo4j_password="x", abstention_guard=False)
    assert abstention_retry_prompt(off) is None
    prompt = abstention_retry_prompt(Settings(_env_file=None, neo4j_password="x"))
    assert prompt is not None and "do not answer this question" in prompt.text
