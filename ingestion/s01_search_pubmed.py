import argparse
import logging
import sys
from collections.abc import Iterator, Sequence
from datetime import UTC, datetime
from pathlib import Path

from pydantic import BaseModel

from backend.config import PROJECT_ROOT, Condition, get_settings, load_conditions
from ingestion.ncbi import MAX_ESEARCH_RESULTS, NcbiClient

logger = logging.getLogger(__name__)

RAW_DIR = PROJECT_ROOT / "data" / "raw"
CACHE_DIR = PROJECT_ROOT / "data" / "cache" / "ncbi"
OUTPUT_FILENAME = "pmids.json"

SORT = "pub_date"
PAGE_SIZE = 5000
EARLIEST_YEAR = 1800

SYSTEMATIC_FILTER = "(meta-analysis[pt] OR systematic review[pt])"
RCT_FILTER = "randomized controlled trial[pt]"
NON_RESEARCH_FILTER = (
    '(editorial[pt] OR comment[pt] OR letter[pt] OR news[pt] OR "published erratum"[pt])'
)
TIER_LABELS = {
    1: "Meta-analyses and systematic reviews",
    2: "Randomized controlled trials",
    3: "Other research, newest first",
}


class SearchError(Exception):
    pass


class SelectedPmid(BaseModel):
    pmid: str
    tier: int


class SearchResult(BaseModel):
    condition: str
    base_query: str
    retrieved_at: datetime
    total_hits: int
    tier_counts: dict[int, int]
    selected_counts: dict[int, int]
    pmids: list[SelectedPmid]


def build_base_query(condition_query: str) -> str:
    return f'({condition_query}) NOT "retracted publication"[pt]'


def build_tier_queries(base_query: str) -> dict[int, str]:
    return {
        1: f"({base_query}) AND {SYSTEMATIC_FILTER}",
        2: f"({base_query}) AND {RCT_FILTER}",
        3: (f"({base_query}) NOT ({SYSTEMATIC_FILTER} OR {RCT_FILTER}) NOT {NON_RESEARCH_FILTER}"),
    }


def count_hits(client: NcbiClient, query: str) -> int:
    count, _ = client.esearch(query, retmax=0, sort=SORT)
    return count


def _iter_pages(client: NcbiClient, query: str, count: int) -> Iterator[str]:
    for retstart in range(0, count, PAGE_SIZE):
        _, pmids = client.esearch(
            query, retstart=retstart, retmax=min(PAGE_SIZE, count - retstart), sort=SORT
        )
        if not pmids:
            return
        yield from pmids


def _iter_year_ranges(client: NcbiClient, query: str, first: int, last: int) -> Iterator[str]:
    ranged = f"({query}) AND ({first}:{last}[dp])"
    count = count_hits(client, ranged)
    if count == 0:
        return
    if count <= MAX_ESEARCH_RESULTS:
        yield from _iter_pages(client, ranged, count)
        return
    if first == last:
        raise SearchError(
            f"{first} alone has {count:,} hits, above PubMed's {MAX_ESEARCH_RESULTS:,} limit"
        )
    middle = (first + last) // 2
    # Newer half first keeps the overall order newest first.
    yield from _iter_year_ranges(client, query, middle + 1, last)
    yield from _iter_year_ranges(client, query, first, middle)


def iter_pmids(client: NcbiClient, query: str, count: int) -> Iterator[str]:
    """Yield a query's PMIDs newest first, splitting by year when PubMed's cap applies."""
    if count <= MAX_ESEARCH_RESULTS:
        yield from _iter_pages(client, query, count)
    else:
        yield from _iter_year_ranges(client, query, EARLIEST_YEAR, datetime.now(UTC).year)


def select_pmids(
    client: NcbiClient, tier_queries: dict[int, str], max_papers: int
) -> tuple[dict[int, int], list[SelectedPmid]]:
    tier_counts: dict[int, int] = {}
    selected: list[SelectedPmid] = []
    seen: set[str] = set()

    for tier, query in sorted(tier_queries.items()):
        tier_counts[tier] = count_hits(client, query)
        logger.info("tier %d: %s hits", tier, f"{tier_counts[tier]:,}")
        if len(selected) >= max_papers:
            continue
        # Tiers run in priority order, so a PMID already seen keeps its higher tier.
        for pmid in iter_pmids(client, query, tier_counts[tier]):
            if pmid in seen:
                continue
            seen.add(pmid)
            selected.append(SelectedPmid(pmid=pmid, tier=tier))
            if len(selected) >= max_papers:
                break

    return tier_counts, selected


def run_search(client: NcbiClient, key: str, condition: Condition) -> SearchResult:
    base_query = build_base_query(condition.query)
    total_hits = count_hits(client, base_query)
    tier_counts, selected = select_pmids(
        client, build_tier_queries(base_query), condition.max_papers
    )
    selected_counts = {tier: 0 for tier in tier_counts}
    for item in selected:
        selected_counts[item.tier] += 1
    return SearchResult(
        condition=key,
        base_query=base_query,
        retrieved_at=datetime.now(UTC),
        total_hits=total_hits,
        tier_counts=tier_counts,
        selected_counts=selected_counts,
        pmids=selected,
    )


def output_path(condition: str) -> Path:
    return RAW_DIR / condition / OUTPUT_FILENAME


def display_path(path: Path) -> str:
    return str(path.relative_to(PROJECT_ROOT)) if path.is_relative_to(PROJECT_ROOT) else str(path)


def write_result(result: SearchResult, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(".tmp")
    tmp_path.write_text(result.model_dump_json(indent=2), encoding="utf-8")
    tmp_path.replace(path)


def read_result(path: Path) -> SearchResult:
    return SearchResult.model_validate_json(path.read_text(encoding="utf-8"))


def format_summary(result: SearchResult) -> str:
    headers = ("Tier", "Description", "Hits", "Selected")
    rows = [
        (
            str(tier),
            TIER_LABELS.get(tier, ""),
            f"{result.tier_counts[tier]:,}",
            f"{result.selected_counts.get(tier, 0):,}",
        )
        for tier in sorted(result.tier_counts)
    ]
    rows.append(("", "Base query", f"{result.total_hits:,}", f"{len(result.pmids):,}"))
    widths = [max(len(row[i]) for row in (headers, *rows)) for i in range(4)]

    def line(row: tuple[str, ...]) -> str:
        return "  ".join(
            cell.rjust(width) if i >= 2 else cell.ljust(width)
            for i, (cell, width) in enumerate(zip(row, widths, strict=True))
        ).rstrip()

    separator = "  ".join("-" * width for width in widths)
    return "\n".join(
        [
            f"Condition: {result.condition}  (retrieved {result.retrieved_at:%Y-%m-%d %H:%M} UTC)",
            line(headers),
            separator,
            *(line(row) for row in rows[:-1]),
            separator,
            line(rows[-1]),
        ]
    )


def build_client(api_key: str, email: str, refresh: bool) -> NcbiClient:
    return NcbiClient(api_key, email, cache_dir=CACHE_DIR, refresh=refresh)


def parse_args(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Search PubMed and select papers by tier.")
    parser.add_argument("--condition", required=True, help="key in config/conditions.yaml")
    parser.add_argument(
        "--force", action="store_true", help="search again even if the output file exists"
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    conditions = load_conditions()
    if args.condition not in conditions:
        raise SystemExit(
            f"unknown condition '{args.condition}'; available: {', '.join(sorted(conditions))}"
        )

    path = output_path(args.condition)
    if path.exists() and not args.force:
        print(f"Using existing {display_path(path)} (pass --force to search again)")
        print(format_summary(read_result(path)))
        return 0

    settings = get_settings()
    api_key, email = settings.ncbi_api_key, settings.ncbi_email
    if api_key is None or not email:
        missing = [
            name for name, value in (("NCBI_API_KEY", api_key), ("NCBI_EMAIL", email)) if not value
        ]
        raise SystemExit(f"set {' and '.join(missing)} in .env")

    with build_client(api_key.get_secret_value(), email, refresh=args.force) as client:
        result = run_search(client, args.condition, conditions[args.condition])

    write_result(result, path)
    print(format_summary(result))
    print(f"Saved {len(result.pmids):,} PMIDs to {display_path(path)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
