import argparse
import logging
import sys
from collections.abc import Sequence

from pydantic import ValidationError

from backend.config import Settings, get_settings
from backend.retrieval.encoders import ModelNotCachedError
from backend.retrieval.retriever import (
    DEFAULT_TOP_K,
    DEFAULT_TOP_N,
    RetrievalFilters,
    RetrievalResult,
    Retriever,
    RetrieverError,
    build_retriever,
)
from backend.retrieval.vector_index import VectorIndexError

TITLE_WIDTH = 72
PROJECT_LOGGERS = ("backend", "scripts")


def parse_args(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Search the indexed literature.")
    parser.add_argument("question")
    parser.add_argument("--condition", default="pcos", help="key in config/conditions.yaml")
    parser.add_argument("--top", type=int, default=DEFAULT_TOP_N, help="results to show")
    parser.add_argument("--top-k", type=int, default=DEFAULT_TOP_K, help="vector search candidates")
    parser.add_argument("--no-rerank", action="store_true", help="order by vector score only")
    parser.add_argument("--year-from", type=int)
    parser.add_argument("--year-to", type=int)
    parser.add_argument("--study-type", action="append", default=[], help="repeat to allow several")
    return parser.parse_args(argv)


def make_retriever(settings: Settings, rerank: bool) -> Retriever:
    return build_retriever(settings, rerank=rerank)


def _shorten(text: str, width: int) -> str:
    return text if len(text) <= width else text[: width - 3].rstrip() + "..."


def _score(value: float | None) -> str:
    return "-" if value is None else f"{value:.2f}"


def format_result(result: RetrievalResult) -> str:
    lines = [f"Q: {result.question}"]
    if not result.chunks:
        lines.append("  no results")
    else:
        lines.append(
            f"  {'#':>2}  {'rerank':>7}  {'vector':>7}  {'pmid':<9} {'year':<5} "
            f"{'study type':<28} title"
        )
    for chunk in result.chunks:
        flag = "  [low relevance]" if chunk.low_relevance else ""
        lines.append(
            f"  {chunk.rank:>2}  {_score(chunk.rerank_score):>7}  {_score(chunk.vector_score):>7}"
            f"  {chunk.pmid:<9} {chunk.year or '':<5} {_shorten(chunk.study_type, 28):<28} "
            f"{_shorten(chunk.title, TITLE_WIDTH)}{flag}"
        )
    if result.insufficient_evidence:
        lines.append(
            f"  Insufficient evidence: fewer than 2 results score at least {result.min_score:g}"
        )
    t = result.timings
    lines.append(
        f"  {result.candidates} candidates; encode {t.encode_ms:.0f} ms, vector search "
        f"{t.vector_search_ms:.0f} ms, chunk lookup {t.chunk_lookup_ms:.0f} ms, re-rank "
        f"{t.rerank_ms:.0f} ms, total {t.total_ms:.0f} ms"
    )
    if result.reranker_revision:
        lines.append(f"  re-ranker revision {result.reranker_revision}")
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
    rerank = not args.no_rerank
    try:
        with make_retriever(get_settings(), rerank) as retriever:
            result = retriever.retrieve(
                args.question,
                args.condition,
                top_k=args.top_k,
                top_n=args.top,
                filters=filters,
                rerank=rerank,
            )
    except (RetrieverError, ModelNotCachedError, VectorIndexError, ValueError) as error:
        raise SystemExit(str(error)) from None
    print(format_result(result))
    return 0


if __name__ == "__main__":
    sys.exit(main())
