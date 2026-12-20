from typing import Any

import pytest

from backend.config import Settings
from backend.llm import LLMError
from backend.pipelines.vector_rag import VectorRAGPipeline
from backend.prompts.loader import Prompt
from backend.retrieval.retriever import RetrievalFilters, RetrieverError
from scripts import ask
from tests.test_vector_rag import CHUNKS, FakeLLM, FakeRetriever

ANSWER = (
    "Metformin lowered insulin resistance in a meta-analysis of trials [PMID:111]. "
    "Most women with PCOS also benefit from regular exercise programs."
)


class Recorder:
    def __init__(self, retriever: FakeRetriever, llm: FakeLLM) -> None:
        self.pipeline = VectorRAGPipeline(
            retriever=retriever, llm=llm, prompt=Prompt(name="answer", version="v1", text="R")
        )
        self.retriever = retriever
        self.error: Exception | None = None

    def make(self, settings: Settings) -> VectorRAGPipeline:
        if self.error is not None:
            raise self.error
        return self.pipeline


@pytest.fixture
def recorder(monkeypatch: pytest.MonkeyPatch) -> Recorder:
    state = Recorder(FakeRetriever(CHUNKS), FakeLLM(ANSWER))
    monkeypatch.setattr(ask, "get_settings", lambda: Settings(_env_file=None))
    monkeypatch.setattr(ask, "make_pipeline", lambda settings: state.make(settings))
    return state


def test_prints_answer_citations_warnings_and_timings(
    recorder: Recorder, capsys: pytest.CaptureFixture[str]
) -> None:
    assert ask.main(["Does metformin help?"]) == 0

    out = capsys.readouterr().out
    assert out.startswith("Q: Does metformin help?\n\nMetformin lowered insulin resistance")
    assert "Research summary, not medical advice." in out
    assert "PMID 111  2020  Meta-Analysis  Title 111  https://pubmed.ncbi.nlm.nih.gov/111/" in out
    assert 'Sentence without a citation: "Most women with PCOS' in out
    assert "Timings: retrieval" in out and "generation" in out and "total" in out
    assert "Usage: 2,000 input and 250 output tokens, $0.001200; finish reason STOP" in out
    assert "Models: test-llm, test/query@q1, test/cross@c1; prompt answer_v1" in out
    assert recorder.retriever.closed


def test_abstention(recorder: Recorder, capsys: pytest.CaptureFixture[str]) -> None:
    recorder.retriever.insufficient = True
    ask.main(["What causes migraine?"])
    out = capsys.readouterr().out
    assert "Insufficient evidence: the answer abstains." in out
    assert "Citations:" not in out
    assert "finish reason -" in out


def test_options_are_passed_through(recorder: Recorder) -> None:
    ask.main(
        [
            "Q here?",
            "--top",
            "4",
            "--year-from",
            "2018",
            "--study-type",
            "RCT",
            "--condition",
            "pcos",
        ]
    )
    call = recorder.retriever.calls[0]
    assert call["top_n"] == 4
    assert call["filters"] == RetrievalFilters(year_from=2018, study_types=["RCT"])


@pytest.mark.parametrize(
    "error", [RetrieverError("no manifest: run make index"), LLMError("GOOGLE_API_KEY is not set")]
)
def test_errors_become_messages(recorder: Recorder, error: Exception) -> None:
    recorder.error = error
    with pytest.raises(SystemExit, match=str(error)):
        ask.main(["Does metformin help?"])


def test_year_range_in_wrong_order(recorder: Recorder) -> None:
    with pytest.raises(SystemExit, match="year_from must not be later"):
        ask.main(["Q here?", "--year-from", "2024", "--year-to", "2020"])


def test_failure_during_the_run_still_closes(recorder: Recorder, capsys: Any) -> None:
    def fail(*args: Any, **kwargs: Any) -> Any:
        raise LLMError("Gemini did not respond in time")

    recorder.pipeline.run = fail
    with pytest.raises(SystemExit, match="did not respond"):
        ask.main(["Does metformin help?"])
    assert recorder.retriever.closed
