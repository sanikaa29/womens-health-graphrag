import argparse
import logging
import sys
from collections import Counter
from collections.abc import Sequence

from pydantic import BaseModel
from tqdm import tqdm

from backend.config import PROJECT_ROOT
from ingestion.pubmed_parser import Paper
from ingestion.pubtator import MAX_PMIDS_PER_REQUEST, PubTatorClient, PubTatorError
from ingestion.pubtator_parser import Entity, Relation, parse_export
from ingestion.s01_search_pubmed import display_path
from ingestion.s02_fetch_metadata import batches, read_jsonl, write_jsonl

logger = logging.getLogger(__name__)

RAW_DIR = PROJECT_ROOT / "data" / "raw"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
CACHE_DIR = PROJECT_ROOT / "data" / "cache" / "pubtator"
PAPERS_FILENAME = "papers.jsonl"
ENTITIES_FILENAME = "entities.jsonl"
BATCH_SIZE = MAX_PMIDS_PER_REQUEST
TOP_N = 15
MISSING_SHOWN = 10
TOP_TYPES = ("Chemical", "Disease")


class PaperEntities(BaseModel):
    pmid: str
    found: bool
    entities: list[Entity]
    relations: list[Relation]
    skipped: int


def fetch_entities(
    client: PubTatorClient, pmids: Sequence[str], *, progress: bool = True
) -> list[PaperEntities]:
    annotated: dict[str, PaperEntities] = {}
    for batch in tqdm(
        batches(pmids, BATCH_SIZE), desc="pubtator", unit="batch", disable=not progress
    ):
        requested = set(batch)
        for pmid, paper in parse_export(client.export(batch)).items():
            if pmid not in requested:
                logger.warning("ignoring PMID %s, which was not requested", pmid)
                continue
            annotated[pmid] = PaperEntities(
                pmid=pmid,
                found=True,
                entities=paper.entities,
                relations=paper.relations,
                skipped=paper.skipped,
            )

    results = [
        annotated.get(pmid)
        or PaperEntities(pmid=pmid, found=False, entities=[], relations=[], skipped=0)
        for pmid in pmids
    ]
    missing = sum(not result.found for result in results)
    if missing:
        logger.warning("PubTator3 returned nothing for %d papers", missing)
    return results


def _table(rows: Sequence[Sequence[str]], right_from: int = 1) -> list[str]:
    widths = [max(len(row[i]) for row in rows) for i in range(len(rows[0]))] if rows else []
    return [
        "  "
        + "  ".join(
            cell.rjust(width) if i >= right_from else cell.ljust(width)
            for i, (cell, width) in enumerate(zip(row, widths, strict=True))
        ).rstrip()
        for row in rows
    ]


def _top_entities(results: Sequence[PaperEntities], entity_type: str) -> list[tuple[str, str, int]]:
    papers: Counter[str] = Counter()
    labels: dict[str, Counter[str]] = {}
    for result in results:
        for entity in result.entities:
            if entity.type != entity_type:
                continue
            papers[entity.identifier] += 1
            labels.setdefault(entity.identifier, Counter())[entity.concept_name or entity.name] += 1
    return [
        (labels[identifier].most_common(1)[0][0], identifier, count)
        for identifier, count in papers.most_common(TOP_N)
    ]


def format_summary(results: Sequence[PaperEntities]) -> str:
    found = [r for r in results if r.found]
    annotated = sum(1 for r in found if r.entities)
    missing = [r.pmid for r in results if not r.found]

    lines = [
        f"Papers: {len(results):,}",
        f"  annotated              {annotated:,}",
        f"  returned, no entities  {len(found) - annotated:,}",
        f"  not returned           {len(missing):,}",
    ]
    if missing:
        more = len(missing) - MISSING_SHOWN
        lines.append(
            f"  {', '.join(missing[:MISSING_SHOWN])}{f' and {more} more' if more > 0 else ''}"
        )

    mentions = Counter(e.type for r in results for e in r.entities)
    distinct = {
        entity_type: len(
            {e.identifier for r in results for e in r.entities if e.type == entity_type}
        )
        for entity_type in mentions
    }
    lines.append("Entities by type (per paper, distinct):")
    lines.extend(
        _table(
            [
                (entity_type, f"{count:,}", f"{distinct[entity_type]:,}")
                for entity_type, count in mentions.most_common()
            ]
        )
    )

    for entity_type in TOP_TYPES:
        top = _top_entities(results, entity_type)
        lines.append(f"Top {TOP_N} {entity_type.lower()}s by papers:")
        lines.extend(
            _table([(label, identifier, f"{count:,}") for label, identifier, count in top], 2)
        )

    relations = Counter(rel.type for r in results for rel in r.relations)
    lines.append(f"Relations: {sum(relations.values()):,}")
    lines.extend(_table([(rel_type, f"{count:,}") for rel_type, count in relations.most_common()]))

    lines.append(f"Skipped annotations without an identifier: {sum(r.skipped for r in results):,}")
    return "\n".join(lines)


def build_client(refresh: bool = False, offline: bool = False) -> PubTatorClient:
    return PubTatorClient(cache_dir=CACHE_DIR, refresh=refresh, offline=offline)


def parse_args(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Fetch PubTator3 entities and relations.")
    parser.add_argument("--condition", required=True, help="key in config/conditions.yaml")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--force", action="store_true", help="fetch again even if entities.jsonl exists"
    )
    mode.add_argument(
        "--reparse",
        action="store_true",
        help="rebuild entities.jsonl from cached responses without network calls",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    papers_path = RAW_DIR / args.condition / PAPERS_FILENAME
    if not papers_path.exists():
        raise SystemExit(
            f"{display_path(papers_path)} not found: run "
            f"python -m ingestion.s02_fetch_metadata --condition {args.condition} first"
        )
    output_path = PROCESSED_DIR / args.condition / ENTITIES_FILENAME

    if output_path.exists() and not (args.force or args.reparse):
        if output_path.stat().st_mtime >= papers_path.stat().st_mtime:
            print(f"Using existing {display_path(output_path)} (pass --force to fetch again)")
            print(format_summary(read_jsonl(output_path, PaperEntities)))
            return 0
        print(f"{display_path(papers_path)} has changed: rebuilding, reusing cached batches")

    pmids = [paper.pmid for paper in read_jsonl(papers_path, Paper)]
    try:
        with build_client(refresh=args.force, offline=args.reparse) as client:
            results = fetch_entities(client, pmids)
            downloads, cache_hits = client.downloads, client.cache_hits
    except PubTatorError:
        if not args.reparse:
            raise
        raise SystemExit(
            "a batch is not in the cache: run without --reparse to download it"
        ) from None

    write_jsonl(output_path, results)
    print(format_summary(results))
    print(f"PubTator3 batches: {downloads} downloaded, {cache_hits} from cache")
    print(f"Saved {len(results):,} papers to {display_path(output_path)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
