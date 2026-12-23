from typing import Any

import pytest

from backend.config import Settings, load_agent_config
from backend.graph.queries import GraphUnavailableError
from backend.pipelines.agent_rag import AgentRAGPipeline
from backend.pipelines.vector_rag import VectorRAGPipeline
from backend.prompts.loader import Prompt
from scripts import compare
from tests.test_graph_rag import (
    GRAPH_ANSWER,
    IR,
    MET_IR,
    METFORMIN,
    FakeQueries,
    candidate,
    make_graph_pipeline,
)
from tests.test_vector_rag import CHUNKS, FakeLLM, FakeRetriever

VECTOR_ANSWER = "Metformin lowered insulin resistance in a meta-analysis of trials [PMID:111]."


class Pipelines:
    def __init__(self) -> None:
        self.retriever = FakeRetriever(CHUNKS)
        self.queries = FakeQueries([candidate("pcos:tx:met>ir", METFORMIN, IR)], [MET_IR])
        self.vector = VectorRAGPipeline(
            retriever=self.retriever,
            llm=FakeLLM(VECTOR_ANSWER),
            prompt=Prompt(name="answer", version="v1", text="R"),
        )
        self.graph = make_graph_pipeline(self.queries, FakeLLM(GRAPH_ANSWER), self.retriever)
        self.agent = AgentRAGPipeline(
            vector=self.vector, graph=self.graph, config=load_agent_config()
        )
        self.asked: list[list[str]] = []

    def make(self, settings: Settings, names: list[str]) -> dict[str, Any]:
        self.asked.append(list(names))
        return {"vector": self.vector, "graph": self.graph, "agent": self.agent}


@pytest.fixture
def pipelines(monkeypatch: pytest.MonkeyPatch) -> Pipelines:
    state = Pipelines()
    monkeypatch.setattr(compare, "get_settings", lambda: Settings(_env_file=None))
    monkeypatch.setattr(compare, "make_pipelines", state.make)
    return state


def test_prints_both_answers_with_findings_timings_and_tokens(
    pipelines: Pipelines, capsys: pytest.CaptureFixture[str]
) -> None:
    assert compare.main(["Does metformin improve insulin resistance in PCOS?"]) == 0

    out = capsys.readouterr().out
    assert out.startswith("Q: Does metformin improve insulin resistance in PCOS?\n\n== Vector RAG")
    out, agent = out.split("== Agent RAG ==")
    vector, graph = out.split("== GraphRAG ==")
    assert "Route: graph" in agent
    assert "  route        graph" in agent
    assert "finding Metformin -> Insulin Resistance: 3 papers, Conflicting" in agent
    assert "Route:" not in graph and "Route:" not in vector
    assert "Metformin lowered insulin resistance" in vector
    assert "PMID 111  2020  Meta-Analysis  Title 111" in vector
    assert "Findings" not in vector
    assert "Timings: retrieval" in vector and "graph" not in vector.split("Timings:")[1]
    assert "Tokens: 2,000 input, 250 output; finish reason STOP; prompt answer_v1" in vector

    assert "The evidence graph grades this finding Conflicting" in graph
    assert "  1. Metformin -> Insulin Resistance (treatment_effect)" in graph
    assert (
        "     grade Conflicting, agreement 0.62, direction +1; "
        "1 supporting, 1 contradicting, 1 mixed"
    ) in graph
    assert '         +1  PMID 444  Meta-Analysis  2020: "Exact sentence of 444."' in graph
    assert '          0  PMID 555  Cohort  2020: "Exact sentence of 555."' in graph
    assert "mixed  PMID 666" in graph
    assert "PMID 444  2020  Meta-Analysis  Title 444" in graph
    assert ", graph " in graph and "prompt answer_graph_v1" in graph
    assert "Warnings: none" in graph
    assert pipelines.retriever.closed and pipelines.queries.closed


def test_abstentions_show_in_all_three(
    pipelines: Pipelines, capsys: pytest.CaptureFixture[str]
) -> None:
    pipelines.retriever.insufficient = True
    pipelines.queries._candidates = []

    compare.main(["What causes migraine headaches?"])

    out = capsys.readouterr().out
    assert out.count("Insufficient evidence: the answer abstains.") == 3
    assert "Findings: none" in out
    assert out.count("Citations: none") == 3
    assert "Route: abstain" in out


def test_neo4j_failure_is_a_message_and_still_closes(pipelines: Pipelines) -> None:
    pipelines.queries.error = GraphUnavailableError("Neo4j is unavailable: refused")

    with pytest.raises(SystemExit, match="Neo4j is unavailable: refused"):
        compare.main(["Does metformin help?"])
    assert pipelines.retriever.closed and pipelines.queries.closed


def test_options_reach_both_pipelines(pipelines: Pipelines, capsys: Any) -> None:
    compare.main(["Does metformin help?", "--top", "4", "--condition", "pcos"])

    assert [call["top_n"] for call in pipelines.retriever.calls] == [4, 4, 4]
    assert {call["condition"] for call in pipelines.retriever.calls} == {"pcos"}


def test_pipelines_can_be_chosen(pipelines: Pipelines, capsys: pytest.CaptureFixture[str]) -> None:
    compare.main(["Does metformin help?", "--pipelines", "agent,vector"])

    out = capsys.readouterr().out
    assert pipelines.asked == [["agent", "vector"]]
    assert out.index("== Agent RAG ==") < out.index("== Vector RAG ==")
    assert "== GraphRAG ==" not in out


def test_unknown_pipelines_are_rejected(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit):
        compare.parse_args(["Q?", "--pipelines", "vector,hybrid"])
    assert "choose from vector, graph, agent" in capsys.readouterr().err
