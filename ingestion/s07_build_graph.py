import argparse
import logging
import sys
import time
from collections.abc import Callable, Mapping, Sequence

import numpy as np
from neo4j import Driver, GraphDatabase
from neo4j.exceptions import AuthError, ServiceUnavailable
from pydantic import BaseModel, Field

from backend.claims.models import Claim
from backend.config import (
    PROCESSED_DIR,
    ConceptOverrides,
    GradingConfig,
    NormalizationConfig,
    Settings,
    get_settings,
    load_claim_corrections,
    load_concept_overrides,
    load_evidence_weights,
    load_grading_config,
    load_normalization_config,
)
from backend.graph.corrections import CorrectionResult, apply_corrections, correction_lines
from backend.graph.findings import build_findings
from backend.graph.loader import (
    GraphRows,
    GraphWriter,
    LoadCounts,
    SentencePlace,
    apply_concept_map,
    build_rows,
    claim_concepts,
    entity_names,
    fingerprint,
    group_entities,
    read_finished_claims,
    with_findings,
)
from backend.graph.normalize import EmbeddingCache, normalize_concepts
from backend.graph.schema import ensure_schema
from backend.graph.summary import FindingDetail, GraphSummary, summarize_graph
from backend.retrieval.chunk_store import STORE_FILENAME, ChunkStore
from backend.retrieval.encoders import MedCPTEncoder
from backend.retrieval.records import StoredEntity, StoredPaper
from ingestion.s01_search_pubmed import display_path
from ingestion.s04_build_store import BUILT_AT_KEY
from ingestion.s06_extract_claims import CLAIMS_FILENAME, PROMPT_NAME, RUNS_FILENAME

logger = logging.getLogger(__name__)

EMBEDDINGS_FILENAME = "concept_embeddings.npz"


class BuildResult(BaseModel):
    skipped: bool
    counts: LoadCounts | None
    claims_skipped: dict[str, int]
    seconds: float
    corrections: list[CorrectionResult] = Field(default_factory=list)


def extraction_model(settings: Settings) -> str:
    if settings.extraction_llm_provider == "gemini":
        if not settings.gemini_model:
            raise SystemExit("GEMINI_MODEL is not set in .env")
        return settings.gemini_model
    return settings.ollama_model


class GraphRules(BaseModel):
    normalization: NormalizationConfig
    overrides: ConceptOverrides
    grading: GradingConfig
    embedding_model: str


def graph_rows(
    condition: str,
    papers: Sequence[StoredPaper],
    entities: Mapping[str, Sequence[StoredEntity]],
    finished: Sequence[Claim],
    weights: Mapping[str, float],
    places: Mapping[str, SentencePlace],
    rules: GraphRules,
    embed: Callable[[Sequence[str]], Mapping[str, np.ndarray]],
) -> GraphRows:
    """Everything the graph holds: papers, mentions and claims, then the claims' concepts
    normalized, and the findings they make, with stances, evidence links and grades."""
    rows = build_rows(
        papers,
        entities,
        finished,
        weights,
        rules.normalization,
        places,
        text_concepts=rules.overrides.text_concepts,
    )
    concepts, usage = claim_concepts(rows)
    names = entity_names(e for paper_entities in entities.values() for e in paper_entities)
    concept_map = normalize_concepts(
        concepts, usage, names, embed, rules.normalization, rules.overrides
    )
    rows = apply_concept_map(rows, concept_map, condition)
    study_types = {p.pmid: p.study_type for p in papers}
    findings = build_findings(rows.claims, study_types, weights, rules.grading, condition)
    return with_findings(rows, findings)


def build_graph(
    writer: GraphWriter,
    condition: str,
    make_rows: Callable[[], GraphRows],
    value: str,
    *,
    force: bool,
) -> LoadCounts | None:
    """Rebuilds the condition's graph unless it was last built from the same inputs. Returns
    None when the build is skipped. Rows are made before anything is removed, so a failure
    there leaves the previous graph in place."""
    if not force and writer.stored_fingerprint(condition) == value:
        return None
    rows = make_rows()
    writer.clear_condition(condition)
    counts = writer.load(rows)
    writer.remove_orphans()
    writer.record_build(condition, value)
    return counts


def _counts(items: Sequence[tuple[str, int]]) -> str:
    return ", ".join(f"{name} {count:,}" for name, count in items) or "none"


def _finding_line(f: FindingDetail) -> str:
    versus = f" vs {f.comparator}" if f.comparator else ""
    return (
        f"  {f.papers:>3} papers  {f.subject} -> {f.outcome}{versus} ({f.claim_type})  "
        f"{f.grade}, agreement {f.agreement:.2f}, weight +1: {f.weight_positive:.2f}, "
        f"0: {f.weight_null:.2f}, -1: {f.weight_negative:.2f}, mixed: {f.weight_mixed:.2f}"
    )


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
        *correction_lines(result.corrections),
        f"Claim concepts: {summary.entity_concepts:,} from entities "
        f"({summary.entity_concepts / total_concepts:.0%}), {summary.text_concepts:,} from text "
        f"({summary.text_concepts / total_concepts:.0%})",
        f"Concepts merged: automatic {summary.merged_auto:,}, override {summary.merged_override:,}",
        f"Findings with 2 or more papers: {summary.shared_before_merges:,} before merges, "
        f"{summary.shared_findings:,} after",
        f"Evidence links: {_counts([(c.name, c.count) for c in summary.links])}",
        "Grades (all findings / with 2 or more papers): "
        + (", ".join(f"{g.grade} {g.findings:,} / {g.shared:,}" for g in summary.grades) or "none"),
    ]
    if result.counts is not None:
        lines.insert(1, f"Claims loaded: {result.counts.claims:,}")
    for title, concepts in (("subjects", summary.top_subjects), ("outcomes", summary.top_outcomes)):
        lines.append(f"Most common finding {title} (papers):")
        lines.extend(f"  {c.papers:>4}  {c.name}  [{c.key}]" for c in concepts)
    lines.append("Largest findings:")
    lines.extend(_finding_line(f) for f in summary.largest_findings)
    lines.append("Most contested findings:")
    for f in summary.contested_findings:
        lines.append(_finding_line(f))
        lines.extend(
            f"         {s.pmid}  {s.stance:>5}  {s.study_type} ({s.weight:.2f})"
            for s in sorted(f.stances, key=lambda s: (s.stance, s.pmid))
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
    rules = GraphRules(
        normalization=load_normalization_config(),
        overrides=load_concept_overrides(),
        grading=load_grading_config(),
        embedding_model=settings.query_encoder_model,
    )
    finished = read_finished_claims(
        directory / CLAIMS_FILENAME, directory / RUNS_FILENAME, model, prompt_version
    )
    # Before the fingerprint, so a new correction triggers a rebuild.
    corrected, corrections = apply_corrections(finished.claims, load_claim_corrections())
    finished = finished.model_copy(update={"claims": corrected})

    with ChunkStore(store_path) as store:
        built_at = store.build_info().get(BUILT_AT_KEY, "")
        pmids = sorted(store.study_types())
        papers = [paper for pmid in pmids if (paper := store.get_paper(pmid)) is not None]
        entities = group_entities(e for pmid in pmids for e in store.get_entities(pmid))
        places = {
            s.sentence_id: SentencePlace(s.section, s.position)
            for pmid in sorted({c.pmid for c in finished.claims})
            for s in store.get_sentences(pmid)
        }
    value = fingerprint(
        store_built_at=built_at,
        weights=weights,
        model=model,
        prompt_version=prompt_version,
        claims=finished.claims,
        rules=rules.model_dump(mode="json"),
    )
    embed = EmbeddingCache(
        directory / EMBEDDINGS_FILENAME,
        settings.query_encoder_model,
        lambda: MedCPTEncoder.from_settings(settings),
    )

    def make_rows() -> GraphRows:
        return graph_rows(
            args.condition, papers, entities, finished.claims, weights, places, rules, embed
        )

    started = time.perf_counter()
    try:
        with connect(settings) as driver:
            ensure_schema(driver)
            writer = GraphWriter(driver)
            counts = build_graph(writer, args.condition, make_rows, value, force=args.force)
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
        corrections=corrections,
    )
    print(f"Model {model}, prompt {prompt_version}")
    print(format_summary(result, summary))
    return 0


if __name__ == "__main__":
    sys.exit(main())
