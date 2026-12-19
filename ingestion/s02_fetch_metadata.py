import argparse
import logging
import sys
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path

from pydantic import BaseModel
from tqdm import tqdm

from backend.config import PROJECT_ROOT, get_settings, load_evidence_weights
from ingestion.ncbi import MAX_EFETCH_IDS, NcbiClient, NcbiError
from ingestion.pubmed_parser import OTHER_STUDY_TYPE, Paper, parse_articles
from ingestion.s01_search_pubmed import SearchResult, display_path, read_result

logger = logging.getLogger(__name__)

RAW_DIR = PROJECT_ROOT / "data" / "raw"
CACHE_DIR = PROJECT_ROOT / "data" / "cache" / "ncbi"
PMIDS_FILENAME = "pmids.json"
PAPERS_FILENAME = "papers.jsonl"
EXCLUDED_FILENAME = "excluded.jsonl"
BATCH_SIZE = MAX_EFETCH_IDS
MISSING_SHOWN = 10

NO_ABSTRACT = "no_abstract"
BOOK_ARTICLE = "book_article"


class ExcludedPaper(BaseModel):
    pmid: str
    tier: int | None
    reason: str


class FetchOutcome(BaseModel):
    papers: list[Paper]
    excluded: list[ExcludedPaper]
    missing: list[str]


def batches(items: Sequence[str], size: int) -> list[list[str]]:
    return [list(items[start : start + size]) for start in range(0, len(items), size)]


def fetch_papers(
    client: NcbiClient,
    search: SearchResult,
    weights: Mapping[str, float],
    *,
    progress: bool = True,
) -> FetchOutcome:
    order = [item.pmid for item in search.pmids]
    tiers = {item.pmid: item.tier for item in search.pmids}
    parsed: dict[str, Paper] = {}
    books: set[str] = set()

    for batch in tqdm(
        batches(order, BATCH_SIZE), desc="efetch", unit="batch", disable=not progress
    ):
        result = parse_articles(
            client.efetch(batch), condition=search.condition, tiers=tiers, weights=weights
        )
        requested = set(batch)
        for paper in result.papers:
            if paper.pmid in requested:
                parsed[paper.pmid] = paper
            else:
                logger.warning("ignoring PMID %s, which was not requested", paper.pmid)
        books.update(pmid for pmid in result.book_pmids if pmid in requested)

    papers: list[Paper] = []
    excluded: list[ExcludedPaper] = []
    missing: list[str] = []
    for pmid in order:
        if pmid in books:
            excluded.append(ExcludedPaper(pmid=pmid, tier=tiers[pmid], reason=BOOK_ARTICLE))
        elif pmid not in parsed:
            missing.append(pmid)
        elif not parsed[pmid].abstract:
            excluded.append(ExcludedPaper(pmid=pmid, tier=tiers[pmid], reason=NO_ABSTRACT))
        else:
            papers.append(parsed[pmid])

    if missing:
        logger.warning("%d requested PMIDs were not returned by PubMed", len(missing))
    return FetchOutcome(papers=papers, excluded=excluded, missing=missing)


def write_jsonl(path: Path, records: Iterable[BaseModel]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(".tmp")
    with tmp_path.open("w", encoding="utf-8") as f:
        for record in records:
            f.write(record.model_dump_json())
            f.write("\n")
    tmp_path.replace(path)


def read_jsonl[M: BaseModel](path: Path, model: type[M]) -> list[M]:
    if not path.exists():
        return []
    with path.open(encoding="utf-8") as f:
        return [model.model_validate_json(line) for line in f if line.strip()]


def write_outcome(outcome: FetchOutcome, directory: Path) -> None:
    # papers.jsonl is written last: its presence marks the step as complete.
    write_jsonl(directory / EXCLUDED_FILENAME, outcome.excluded)
    write_jsonl(directory / PAPERS_FILENAME, outcome.papers)


def load_outcome(directory: Path, search: SearchResult) -> FetchOutcome:
    papers = read_jsonl(directory / PAPERS_FILENAME, Paper)
    excluded = read_jsonl(directory / EXCLUDED_FILENAME, ExcludedPaper)
    accounted = {p.pmid for p in papers} | {e.pmid for e in excluded}
    missing = [item.pmid for item in search.pmids if item.pmid not in accounted]
    return FetchOutcome(papers=papers, excluded=excluded, missing=missing)


def _share(part: int, whole: int) -> str:
    return f"{part:,} of {whole:,} ({part / whole:.1%})" if whole else "0 of 0"


def _table(rows: list[tuple[str, int]], indent: str = "  ") -> list[str]:
    width = max((len(label) for label, _ in rows), default=0)
    count_width = max((len(f"{count:,}") for _, count in rows), default=0)
    return [f"{indent}{label.ljust(width)}  {count:>{count_width},}" for label, count in rows]


def format_summary(outcome: FetchOutcome, weights: Mapping[str, float]) -> str:
    papers = outcome.papers
    total = len(papers)
    lines = [f"Papers written: {total:,}"]

    reasons = Counter(item.reason for item in outcome.excluded)
    lines.append(f"Excluded: {len(outcome.excluded):,}")
    lines.extend(_table(sorted(reasons.items())))

    lines.append(f"Missing from PubMed: {len(outcome.missing):,}")
    if outcome.missing:
        shown = ", ".join(outcome.missing[:MISSING_SHOWN])
        more = len(outcome.missing) - MISSING_SHOWN
        lines.append(f"  {shown}{f' and {more} more' if more > 0 else ''}")

    study_types = Counter(paper.study_type for paper in papers)
    ranked = [name for name in weights if name != "default"] + [OTHER_STUDY_TYPE]
    lines.append("By study type:")
    lines.extend(_table([(name, study_types[name]) for name in ranked if study_types[name]]))

    years = Counter(paper.year for paper in papers)
    lines.append("By year:")
    lines.extend(
        _table(
            [
                (str(year) if year is not None else "unknown", years[year])
                for year in sorted(years, key=lambda y: (y is None, y or 0))
            ]
        )
    )

    structured = sum(1 for paper in papers if paper.abstract_sections)
    with_pmcid = sum(1 for paper in papers if paper.pmcid)
    lines.append(f"Structured abstracts: {_share(structured, total)}")
    lines.append(f"With a PMCID: {_share(with_pmcid, total)}")
    return "\n".join(lines)


def build_client(api_key: str, email: str, refresh: bool) -> NcbiClient:
    return NcbiClient(api_key, email, cache_dir=CACHE_DIR, refresh=refresh)


def build_offline_client() -> NcbiClient:
    # Cache keys never include credentials, so cached responses work without them.
    return NcbiClient(None, "", cache_dir=CACHE_DIR, offline=True)


def parse_args(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Fetch and parse PubMed metadata.")
    parser.add_argument("--condition", required=True, help="key in config/conditions.yaml")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--force", action="store_true", help="fetch again even if papers.jsonl exists"
    )
    mode.add_argument(
        "--reparse",
        action="store_true",
        help="rebuild papers.jsonl from cached XML without network calls",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    directory = RAW_DIR / args.condition
    pmids_path = directory / PMIDS_FILENAME
    if not pmids_path.exists():
        raise SystemExit(
            f"{display_path(pmids_path)} not found: run "
            f"python -m ingestion.s01_search_pubmed --condition {args.condition} first"
        )
    search = read_result(pmids_path)
    weights = load_evidence_weights()

    papers_path = directory / PAPERS_FILENAME
    if args.reparse:
        try:
            with build_offline_client() as client:
                outcome = fetch_papers(client, search, weights)
        except NcbiError:
            raise SystemExit(
                "a batch is not in the cache: run without --reparse to download it"
            ) from None
        write_outcome(outcome, directory)
        print(format_summary(outcome, weights))
        print(f"Rebuilt {len(outcome.papers):,} papers from cache: {display_path(papers_path)}")
        return 0

    if papers_path.exists() and not args.force:
        if papers_path.stat().st_mtime >= pmids_path.stat().st_mtime:
            print(f"Using existing {display_path(papers_path)} (pass --force to fetch again)")
            print(format_summary(load_outcome(directory, search), weights))
            return 0
        print(f"{display_path(pmids_path)} has changed: rebuilding, reusing cached batches")

    settings = get_settings()
    api_key, email = settings.ncbi_api_key, settings.ncbi_email
    if api_key is None or not email:
        missing = [
            name for name, value in (("NCBI_API_KEY", api_key), ("NCBI_EMAIL", email)) if not value
        ]
        raise SystemExit(f"set {' and '.join(missing)} in .env")

    with build_client(api_key.get_secret_value(), email, refresh=args.force) as client:
        outcome = fetch_papers(client, search, weights)
        downloads, cache_hits = client.downloads, client.cache_hits

    write_outcome(outcome, directory)
    print(format_summary(outcome, weights))
    print(f"efetch batches: {downloads} downloaded, {cache_hits} from cache")
    print(f"Saved {len(outcome.papers):,} papers to {display_path(papers_path)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
