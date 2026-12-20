import argparse
import logging
import sys
import textwrap
from collections.abc import Sequence

from pydantic import ValidationError

from backend.config import Settings, get_settings
from backend.llm import LLMError
from backend.pipelines.schemas import QueryResponse
from backend.pipelines.vector_rag import VectorRAGPipeline, build_vector_pipeline
from backend.retrieval.encoders import ModelNotCachedError
from backend.retrieval.retriever import DEFAULT_TOP_N, RetrievalFilters, RetrieverError
from backend.retrieval.vector_index import VectorIndexError

WIDTH = 100
PROJECT_LOGGERS = ("backend", "scripts")


def parse_args(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Answer a question from the indexed literature.")
    parser.add_argument("question")
    parser.add_argument("--condition", default="pcos", help="key in config/conditions.yaml")
    parser.add_argument("--top", type=int, default=DEFAULT_TOP_N, help="sources to retrieve")
    parser.add_argument("--year-from", type=int)
    parser.add_argument("--year-to", type=int)
    parser.add_argument("--study-type", action="append", default=[], help="repeat to allow several")
    return parser.parse_args(argv)


def make_pipeline(settings: Settings) -> VectorRAGPipeline:
    return build_vector_pipeline(settings)


def format_response(response: QueryResponse) -> str:
    lines = [f"Q: {response.question}", ""]
    for paragraph in response.answer.split("\n"):
        lines.extend(textwrap.wrap(paragraph, WIDTH) or [""])
    lines += ["", response.disclaimer]
    if response.insufficient_evidence:
        lines.append("Insufficient evidence: the answer abstains.")
    if response.citations:
        lines += ["", "Citations:"]
        for citation in response.citations:
            lines.append(
                f"  PMID {citation.pmid}  {citation.year or ''}  {citation.study_type}  "
                f"{citation.title}  {citation.url}"
            )
    if response.warnings:
        lines += ["", "Warnings:"]
        lines += [f"  - {warning}" for warning in response.warnings]
    t, u = response.timings, response.usage
    lines += [
        "",
        f"Timings: retrieval {t.retrieval_ms:.0f} ms, generation {t.generation_ms:.0f} ms, "
        f"total {t.total_ms:.0f} ms",
        f"Usage: {u.input_tokens:,} input and {u.output_tokens:,} output tokens, "
        f"${u.cost_usd:.6f}; finish reason {response.finish_reason or '-'}",
        f"Models: {response.models.llm}, {response.models.query_encoder}, "
        f"{response.models.reranker or 'no re-ranker'}; prompt {response.prompt_version}",
        f"Trace: {response.trace_id}",
    ]
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    # Client libraries log every HTTP request at INFO; only this project's messages are shown.
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(message)s")
    for name in PROJECT_LOGGERS:
        logging.getLogger(name).setLevel(logging.INFO)
    try:
        filters = RetrievalFilters(
            year_from=args.year_from, year_to=args.year_to, study_types=args.study_type
        )
    except ValidationError as error:
        raise SystemExit(error.errors()[0]["msg"]) from None
    try:
        pipeline = make_pipeline(get_settings())
        try:
            response = pipeline.run(args.question, args.condition, top_n=args.top, filters=filters)
        finally:
            pipeline.close()
    except (
        RetrieverError,
        ModelNotCachedError,
        VectorIndexError,
        LLMError,
        ValueError,
    ) as error:
        raise SystemExit(str(error)) from None
    print(format_response(response))
    return 0


if __name__ == "__main__":
    sys.exit(main())
