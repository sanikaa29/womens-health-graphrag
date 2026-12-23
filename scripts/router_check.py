import argparse
import logging
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Protocol

from backend.config import Settings, get_settings
from backend.evaluation.router_check import (
    ROUTER_QUESTIONS,
    RouterDecision,
    format_report,
    load_router_questions,
)
from backend.graph.queries import GraphUnavailableError
from backend.pipelines.agent_rag import AgentState, build_agent_pipeline
from backend.pipelines.graph_rag import build_graph_pipeline
from backend.pipelines.vector_rag import build_vector_pipeline
from backend.retrieval.encoders import ModelNotCachedError
from backend.retrieval.retriever import RetrieverError
from backend.retrieval.vector_index import VectorIndexError


class Deciding(Protocol):
    def decide(self, question: str, condition: str) -> AgentState: ...


def parse_args(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Check the agent's routing decisions on a labelled set. Calls no LLM."
    )
    parser.add_argument("--dataset", type=Path, default=ROUTER_QUESTIONS)
    return parser.parse_args(argv)


def make_agent(settings: Settings) -> Deciding:
    vector = build_vector_pipeline(settings)
    return build_agent_pipeline(settings, vector, build_graph_pipeline(settings, vector))


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(message)s")
    questions = load_router_questions(args.dataset)
    try:
        agent = make_agent(get_settings())
        decisions = []
        for question in questions:
            state = agent.decide(question.question, question.condition)
            decisions.append(
                RouterDecision(
                    question=question,
                    route=state["route"],
                    reason=state["reasons"][-1],
                    question_type=state.get("question_type"),
                )
            )
    except (
        RetrieverError,
        ModelNotCachedError,
        VectorIndexError,
        GraphUnavailableError,
        ValueError,
    ) as error:
        raise SystemExit(str(error)) from None
    print(format_report(decisions))
    return 0


if __name__ == "__main__":
    sys.exit(main())
