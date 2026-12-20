import argparse
import logging
import sys
import time
from collections.abc import Sequence

from neo4j import Driver, GraphDatabase
from neo4j.exceptions import AuthError, ServiceUnavailable
from pydantic import BaseModel

from backend.config import PROCESSED_DIR, Settings, get_settings, load_evidence_weights
from backend.graph.loader import (
    GraphRows,
    GraphWriter,
    LoadCounts,
    build_rows,
    fingerprint,
    group_entities,
    read_finished_claims,
)
from backend.graph.schema import ensure_schema
from backend.graph.summary import GraphSummary, summarize_graph
from backend.retrieval.chunk_store import STORE_FILENAME, ChunkStore
from ingestion.s01_search_pubmed import display_path
from ingestion.s04_build_store import BUILT_AT_KEY
from ingestion.s06_extract_claims import CLAIMS_FILENAME, PROMPT_NAME, RUNS_FILENAME

logger = logging.getLogger(__name__)


class BuildResult(BaseModel):
    skipped: bool
    counts: LoadCounts | None
    claims_skipped: dict[str, int]
    seconds: float


def extraction_model(settings: Settings) -> str:
    if settings.extraction_llm_provider == "gemini":
        if not settings.gemini_model:
            raise SystemExit("GEMINI_MODEL is not set in .env")
        return settings.gemini_model
    return settings.ollama_model


def build_graph(
    writer: GraphWriter,
    condition: str,
    rows: GraphRows,
    value: str,
    *,
    force: bool,
) -> LoadCounts | None:
    """Rebuilds the condition's graph unless it was last built from the same inputs. Returns
    None when the build is skipped."""
    if not force and writer.stored_fingerprint(condition) == value:
        return None
    writer.clear_condition(condition)
    counts = writer.load(rows)
    writer.remove_orphans()
    writer.record_build(condition, value)
    return counts


def _counts(items: Sequence[tuple[str, int]]) -> str:
    return ", ".join(f"{name} {count:,}" for name, count in items) or "none"


def format_summary(result: BuildResult, summary: GraphSummary) -> str:
    total_concepts = summary.entity_concepts + summary.text_concepts or 1
    if result.skipped:
        status = "Graph is up to date: load skipped (pass --force to rebuild)"
    else:
        assert result.counts is not None
        status = f"Graph rebuilt in {result.seconds:.1f} s"
    lines = [
        status,
        f"Nodes: {_counts([(c.name, c.count) for c in summary.nodes])}",
        f"Relationships: {_counts([(c.name, c.count) for c in summary.relationships])}",
        f"Papers: {summary.papers:,} loaded, {summary.papers_with_claims:,} with claims",
        f"Claims skipped: {_counts(sorted(result.claims_skipped.items()))}",
        f"Claim concepts: {summary.entity_concepts:,} from entities "
        f"({summary.entity_concepts / total_concepts:.0%}), {summary.text_concepts:,} from text "
        f"({summary.text_concepts / total_concepts:.0%})",
    ]
    if result.counts is not None:
        lines.insert(1, f"Claims loaded: {result.counts.claims:,}")
    for title, concepts in (("subjects", summary.top_subjects), ("outcomes", summary.top_outcomes)):
        lines.append(f"Most common {title} (papers):")
        lines.extend(f"  {c.papers:>4}  {c.name}  [{c.key}]" for c in concepts)
    lines.append(f"Findings supported by 2 or more papers: {summary.shared_findings:,}")
    for f in summary.largest_findings:
        types = ", ".join(f"{name} {count}" for name, count in f.study_types)
        lines.append(
            f"  {f.papers:>3} papers  {f.subject} -> {f.outcome} ({f.claim_type})  "
            f"claims +1: {f.positive}, 0: {f.neutral}, -1: {f.negative}  [{types}]"
        )
    return "\n".join(lines)


def connect(settings: Settings) -> Driver:
    if settings.neo4j_password is None:
        raise SystemExit("NEO4J_PASSWORD is not set in .env")
    auth = (settings.neo4j_user, settings.neo4j_password.get_secret_value())
    return GraphDatabase.driver(settings.neo4j_uri, auth=auth)


def parse_args(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Load papers, concepts and claims into Neo4j.")
    parser.add_argument("--condition", required=True, help="key in config/conditions.yaml")
    parser.add_argument(
        "--force", action="store_true", help="rebuild even if the inputs have not changed"
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    logging.getLogger("neo4j").setLevel(logging.WARNING)
    settings = get_settings()
    directory = PROCESSED_DIR / args.condition
    store_path = directory / STORE_FILENAME
    if not store_path.exists():
        raise SystemExit(
            f"{display_path(store_path)} not found: run "
            f"python -m ingestion.s04_build_store --condition {args.condition} first"
        )
    model = extraction_model(settings)
    prompt_version = f"{PROMPT_NAME}_{settings.extraction_prompt_version}"
    weights = load_evidence_weights()
    finished = read_finished_claims(
        directory / CLAIMS_FILENAME, directory / RUNS_FILENAME, model, prompt_version
    )

    with ChunkStore(store_path) as store:
        built_at = store.build_info().get(BUILT_AT_KEY, "")
        pmids = sorted(store.study_types())
        papers = [paper for pmid in pmids if (paper := store.get_paper(pmid)) is not None]
        entities = group_entities(e for pmid in pmids for e in store.get_entities(pmid))
    rows = build_rows(papers, entities, finished.claims, weights)
    value = fingerprint(
        store_built_at=built_at,
        weights=weights,
        model=model,
        prompt_version=prompt_version,
        claims=finished.claims,
    )

    started = time.perf_counter()
    try:
        with connect(settings) as driver:
            ensure_schema(driver)
            counts = build_graph(GraphWriter(driver), args.condition, rows, value, force=args.force)
            summary = summarize_graph(driver, args.condition)
    except (ServiceUnavailable, AuthError) as error:
        raise SystemExit(
            f"Neo4j is not available: {type(error).__name__}; run make neo4j-up"
        ) from error
    result = BuildResult(
        skipped=counts is None,
        counts=counts,
        claims_skipped=finished.skipped,
        seconds=time.perf_counter() - started,
    )
    print(f"Model {model}, prompt {prompt_version}")
    print(format_summary(result, summary))
    return 0


if __name__ == "__main__":
    sys.exit(main())
