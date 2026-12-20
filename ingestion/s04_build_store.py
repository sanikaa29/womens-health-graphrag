import argparse
import logging
import math
import sqlite3
import statistics
import sys
from collections import Counter
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path

from pydantic import BaseModel, ValidationError
from tqdm import tqdm

from backend.config import PROJECT_ROOT, get_settings
from backend.retrieval.chunk_store import ChunkStore, build_store
from backend.retrieval.records import (
    Chunk,
    Sentence,
    StoredEntity,
    StoredPaper,
    StoredRelation,
)
from ingestion.chunking import MAX_TOKENS, TokenCounter, chunk_paper, load_token_counter
from ingestion.pubmed_parser import Paper
from ingestion.s01_search_pubmed import display_path
from ingestion.s02_fetch_metadata import read_jsonl
from ingestion.s03_fetch_entities import PaperEntities
from ingestion.sentences import abstract_sentences

logger = logging.getLogger(__name__)

RAW_DIR = PROJECT_ROOT / "data" / "raw"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
PAPERS_FILENAME = "papers.jsonl"
ENTITIES_FILENAME = "entities.jsonl"
STORE_FILENAME = "chunk_store.sqlite"
SUMMARY_KEY = "summary"
BUILT_AT_KEY = "built_at"


class StoreContents(BaseModel):
    papers: list[StoredPaper]
    sentences: list[Sentence]
    chunks: list[Chunk]
    entities: list[StoredEntity]
    relations: list[StoredRelation]
    unknown_entity_papers: int


class StoreSummary(BaseModel):
    papers: int
    chunks: int
    split_papers: int
    max_chunks_per_paper: int
    tokens_median: int
    tokens_p95: int
    tokens_max: int
    sentences: int
    sentences_per_paper_median: int
    sentences_per_paper_max: int
    entities: int
    relations: int
    unknown_entity_papers: int
    tokenizer: str


def stored_paper(paper: Paper) -> StoredPaper:
    return StoredPaper(
        pmid=paper.pmid,
        title=paper.title,
        abstract=paper.abstract,
        year=paper.year,
        journal=paper.journal,
        doi=paper.doi,
        pmcid=paper.pmcid,
        language=paper.language,
        authors=[author.name for author in paper.authors],
        mesh=[heading.term for heading in paper.mesh],
        pub_types=paper.pub_types,
        study_type=paper.study_type,
        evidence_weight=paper.evidence_weight,
        tier=paper.tier,
        condition=paper.condition,
    )


def prepare_contents(
    papers: Sequence[Paper],
    annotations: Sequence[PaperEntities],
    count: TokenCounter,
    *,
    progress: bool = True,
) -> StoreContents:
    sentences: list[Sentence] = []
    chunks: list[Chunk] = []
    for paper in tqdm(papers, desc="chunking", unit="paper", disable=not progress):
        paper_sentences = abstract_sentences(paper)
        sentences.extend(paper_sentences)
        chunks.extend(chunk_paper(paper, paper_sentences, count))

    known = {paper.pmid for paper in papers}
    entities: list[StoredEntity] = []
    relations: list[StoredRelation] = []
    unknown = 0
    for annotated in annotations:
        if annotated.pmid not in known:
            unknown += 1
            continue
        entities.extend(
            StoredEntity(pmid=annotated.pmid, **entity.model_dump())
            for entity in annotated.entities
        )
        relations.extend(
            StoredRelation(pmid=annotated.pmid, **relation.model_dump())
            for relation in annotated.relations
        )
    if unknown:
        logger.warning("skipping entities for %d papers that are not in papers.jsonl", unknown)

    return StoreContents(
        papers=[stored_paper(paper) for paper in papers],
        sentences=sentences,
        chunks=chunks,
        entities=entities,
        relations=relations,
        unknown_entity_papers=unknown,
    )


def _nearest_rank(sorted_values: Sequence[int], fraction: float) -> int:
    return sorted_values[max(math.ceil(fraction * len(sorted_values)) - 1, 0)]


def summarize(contents: StoreContents, tokenizer: str) -> StoreSummary:
    chunks_per_paper = Counter(chunk.pmid for chunk in contents.chunks)
    sentences_per_paper = Counter(sentence.pmid for sentence in contents.sentences)
    sentence_counts = [sentences_per_paper[paper.pmid] for paper in contents.papers] or [0]
    tokens = sorted(chunk.token_count for chunk in contents.chunks) or [0]
    return StoreSummary(
        papers=len(contents.papers),
        chunks=len(contents.chunks),
        split_papers=sum(1 for count in chunks_per_paper.values() if count > 1),
        max_chunks_per_paper=max(chunks_per_paper.values(), default=0),
        tokens_median=statistics.median_low(tokens),
        tokens_p95=_nearest_rank(tokens, 0.95),
        tokens_max=tokens[-1],
        sentences=len(contents.sentences),
        sentences_per_paper_median=statistics.median_low(sentence_counts),
        sentences_per_paper_max=max(sentence_counts),
        entities=len(contents.entities),
        relations=len(contents.relations),
        unknown_entity_papers=contents.unknown_entity_papers,
        tokenizer=tokenizer,
    )


def format_summary(summary: StoreSummary) -> str:
    lines = [
        f"Papers: {summary.papers:,}",
        f"  one chunk       {summary.papers - summary.split_papers:,}",
        f"  several chunks  {summary.split_papers:,} (at most {summary.max_chunks_per_paper})",
        f"Chunks: {summary.chunks:,}",
        f"  tokens per chunk  median {summary.tokens_median}, p95 {summary.tokens_p95}, "
        f"max {summary.tokens_max} (limit {MAX_TOKENS})",
        f"Sentences: {summary.sentences:,}",
        f"  per paper  median {summary.sentences_per_paper_median}, "
        f"max {summary.sentences_per_paper_max}",
        f"Entities: {summary.entities:,}",
        f"Relations: {summary.relations:,}",
    ]
    if summary.unknown_entity_papers:
        lines.append(
            f"Skipped entities of {summary.unknown_entity_papers:,} papers not in papers.jsonl"
        )
    lines.append(f"Tokenizer: {summary.tokenizer}")
    return "\n".join(lines)


def saved_summary(path: Path) -> StoreSummary | None:
    try:
        with ChunkStore(path) as store:
            return StoreSummary.model_validate_json(store.build_info()[SUMMARY_KEY])
    except (sqlite3.Error, KeyError, ValidationError):
        return None


def build_token_counter(model_name: str) -> TokenCounter:
    try:
        return load_token_counter(model_name)
    except OSError:
        raise SystemExit(
            f"tokenizer files for {model_name} are not cached; download them once with:\n"
            f'  python -c "from transformers import AutoTokenizer; '
            f"AutoTokenizer.from_pretrained('{model_name}')\""
        ) from None


def parse_args(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build the SQLite chunk store from papers and entities."
    )
    parser.add_argument("--condition", required=True, help="key in config/conditions.yaml")
    parser.add_argument(
        "--force", action="store_true", help="rebuild even if the store is up to date"
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    papers_path = RAW_DIR / args.condition / PAPERS_FILENAME
    entities_path = PROCESSED_DIR / args.condition / ENTITIES_FILENAME
    for path, step in ((papers_path, "s02_fetch_metadata"), (entities_path, "s03_fetch_entities")):
        if not path.exists():
            raise SystemExit(
                f"{display_path(path)} not found: run "
                f"python -m ingestion.{step} --condition {args.condition} first"
            )
    store_path = PROCESSED_DIR / args.condition / STORE_FILENAME

    if store_path.exists() and not args.force:
        newest_input = max(papers_path.stat().st_mtime, entities_path.stat().st_mtime)
        if store_path.stat().st_mtime >= newest_input:
            summary = saved_summary(store_path)
            if summary is not None:
                print(f"Using existing {display_path(store_path)} (pass --force to rebuild)")
                print(format_summary(summary))
                return 0
            print(f"{display_path(store_path)} has no readable summary: rebuilding")
        else:
            print("Inputs have changed: rebuilding the store")

    tokenizer = get_settings().article_encoder_model
    count = build_token_counter(tokenizer)
    contents = prepare_contents(
        read_jsonl(papers_path, Paper), read_jsonl(entities_path, PaperEntities), count
    )
    summary = summarize(contents, tokenizer)
    build_store(
        store_path,
        papers=contents.papers,
        sentences=contents.sentences,
        chunks=contents.chunks,
        entities=contents.entities,
        relations=contents.relations,
        info={
            SUMMARY_KEY: summary.model_dump_json(),
            "tokenizer": tokenizer,
            BUILT_AT_KEY: datetime.now(UTC).isoformat(),
        },
    )
    print(format_summary(summary))
    print(f"Saved the chunk store to {display_path(store_path)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
