import argparse
import logging
import sys
from collections.abc import Sequence
from pathlib import Path

from backend.config import feature_flags, get_settings
from backend.evaluation.cache import EvalCache
from backend.evaluation.dev import (
    DEV_QUESTIONS,
    DEV_ROUTER,
    RETRIEVAL_K,
    AnswerRow,
    DevQuestion,
    DevReport,
    RetrievalRow,
    cites_both_sides,
    format_dev_report,
    load_dev_questions,
    recall_at_k,
    reciprocal_rank,
    router_summary,
)
from backend.evaluation.results import RESULTS_DIR
from backend.evaluation.run_eval import (
    DEFAULT_TOP_N,
    answer_key,
    build_pipelines,
    config_hashes,
    read_graph_fingerprint,
    route_heldout,
    tracing_off,
)
from backend.pipelines.schemas import QueryResponse

DEV_DIR = RESULTS_DIR / "dev"


def parse_args(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Measure the agent on the development set: routing and retrieval without an "
        "LLM, and optionally one agent answer per question (cached)."
    )
    parser.add_argument("--label", required=True, help="name of this run, such as baseline")
    parser.add_argument("--answers", action="store_true", help="also answer with the agent")
    parser.add_argument("--questions", type=Path, default=DEV_QUESTIONS)
    parser.add_argument("--router", type=Path, default=DEV_ROUTER)
    parser.add_argument("--out", type=Path, default=DEV_DIR)
    return parser.parse_args(argv)


def answer_row(question: DevQuestion, response: QueryResponse, warnings: int) -> AnswerRow:
    cited = [c.pmid for c in response.citations]
    return AnswerRow(
        question_id=question.id,
        type=question.type,
        route=response.route,
        abstained=response.insufficient_evidence,
        cited=cited,
        both_sides=cites_both_sides(cited, question.sides) if question.sides else None,
        citation_warnings=warnings,
    )


def verifier_warnings(response: QueryResponse) -> int:
    from backend.pipelines.citations import VERIFIER_PREFIX

    return sum(w.startswith(VERIFIER_PREFIX) for w in response.warnings)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(message)s")
    settings = tracing_off(get_settings())
    questions = load_dev_questions(args.questions)
    built = build_pipelines(settings, ["agent"])
    agent = built["agent"]
    retriever = agent.vector.retriever

    decisions = route_heldout(agent, args.router)
    correct, total, wrong = router_summary(decisions)

    retrieval = []
    for question in questions:
        result = retriever.retrieve(question.question, question.condition, top_n=RETRIEVAL_K)
        ranked = [chunk.pmid for chunk in result.chunks]
        retrieval.append(
            RetrievalRow(
                question_id=question.id,
                recall=recall_at_k(question.relevant_pmids, ranked),
                reciprocal_rank=reciprocal_rank(question.relevant_pmids, ranked),
                retrieved=ranked,
            )
        )

    answers = []
    if args.answers:
        cache = EvalCache()
        hashes = config_hashes(settings)
        fingerprint = read_graph_fingerprint(settings, "pcos")
        prompts = {
            "answer": agent.vector.prompt.version,
            "graph_answer": agent.graph.prompt.version if agent.graph else "none",
        }
        for question in questions:
            key = answer_key(
                question,
                "agent",
                llm=agent.vector.llm.model,
                prompt_versions=prompts,
                retriever_models=retriever.models.model_dump(),
                graph_fingerprint=fingerprint,
                config_hashes=hashes,
            )
            response = cache.get_answer(key)
            if response is None:
                response = agent.run(question.question, question.condition, top_n=DEFAULT_TOP_N)
                cache.put_answer(key, response)
            answers.append(answer_row(question, response, verifier_warnings(response)))

    report = DevReport(
        label=args.label,
        flags=feature_flags(settings),
        router_correct=correct,
        router_total=total,
        router_wrong=wrong,
        retrieval=retrieval,
        answers=answers,
    )
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / f"{args.label}.json").write_text(report.model_dump_json(indent=1))
    text = format_dev_report(report)
    (args.out / f"{args.label}.md").write_text(text)
    print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
