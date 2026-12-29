import argparse
import logging
import random
import statistics
import sys
import time
from collections import Counter, defaultdict
from collections.abc import Callable, Iterable, Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal

from pydantic import BaseModel

from backend.claims.extractor import ClaimExtractor, ExtractionError, PaperExtraction
from backend.claims.models import Claim, RejectedClaim
from backend.config import PROCESSED_DIR, Settings, get_settings
from backend.llm import DailyQuotaError, LLMClient, LLMError, Provider, RateLimitError
from backend.prompts.loader import load_prompt
from backend.retrieval.chunk_store import STORE_FILENAME, ChunkStore
from ingestion.s01_search_pubmed import display_path

logger = logging.getLogger(__name__)

CLAIMS_FILENAME = "claims.jsonl"
REJECTED_FILENAME = "rejected_claims.jsonl"
RUNS_FILENAME = "claim_runs.jsonl"
PROMPT_NAME = "extract_claims"
PROJECT_LOGGERS = ("ingestion", "backend")
QUOTA_STATUS = 429
MAX_CONSECUTIVE_QUOTA_ERRORS = 5
# A per-minute limit that outlasts the client's own retries: wait and try the paper again.
MAX_RATE_LIMIT_WAITS = 3
DEFAULT_RATE_LIMIT_WAIT = 60.0


class ClaimRun(BaseModel):
    """One extraction attempt for one paper; a paper is finished once it has an ok run."""

    pmid: str
    model: str
    prompt_version: str
    status: Literal["ok", "failed"]
    error: str | None = None
    claims: int = 0
    rejected: int = 0
    sentences_sent: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    seconds: float
    finished_at: datetime


type RunKey = tuple[str, str, str]


def _append_jsonl(path: Path, records: Iterable[BaseModel]) -> None:
    with path.open("a", encoding="utf-8") as f:
        for record in records:
            f.write(record.model_dump_json())
            f.write("\n")


def _read_jsonl[M: BaseModel](path: Path, model: type[M]) -> list[M]:
    if not path.exists():
        return []
    with path.open(encoding="utf-8") as f:
        return [model.model_validate_json(line) for line in f if line.strip()]


class ClaimFiles:
    """The append-only claim, rejection and run files of one condition."""

    def __init__(self, directory: Path) -> None:
        self.claims_path = directory / CLAIMS_FILENAME
        self.rejected_path = directory / REJECTED_FILENAME
        self.runs_path = directory / RUNS_FILENAME

    def runs(self) -> list[ClaimRun]:
        return _read_jsonl(self.runs_path, ClaimRun)

    def claims(self) -> list[Claim]:
        return _read_jsonl(self.claims_path, Claim)

    def rejected(self) -> list[RejectedClaim]:
        return _read_jsonl(self.rejected_path, RejectedClaim)

    def finished_keys(self) -> set[RunKey]:
        return {(r.pmid, r.model, r.prompt_version) for r in self.runs() if r.status == "ok"}

    def finished(self, model: str, prompt_version: str) -> set[str]:
        return {pmid for pmid, m, p in self.finished_keys() if (m, p) == (model, prompt_version)}

    def remove_unfinished(self) -> int:
        """Drops claim and rejection lines of papers without an ok run. A paper's run line is
        written after its claims, so such lines come from an interrupted paper that will be
        extracted again. Returns the number of lines removed."""
        finished = self.finished_keys()
        removed = 0
        for path, model in ((self.claims_path, Claim), (self.rejected_path, RejectedClaim)):
            records = _read_jsonl(path, model)
            kept = [r for r in records if (r.pmid, r.meta.model, r.meta.prompt_version) in finished]
            if len(kept) < len(records):
                removed += len(records) - len(kept)
                tmp_path = path.with_suffix(".tmp")
                tmp_path.write_text("", encoding="utf-8")
                _append_jsonl(tmp_path, kept)
                tmp_path.replace(path)
        return removed

    def record_success(self, extraction: PaperExtraction, run: ClaimRun) -> None:
        self.claims_path.parent.mkdir(parents=True, exist_ok=True)
        _append_jsonl(self.claims_path, extraction.claims)
        _append_jsonl(self.rejected_path, extraction.rejected)
        _append_jsonl(self.runs_path, [run])

    def record_failure(self, run: ClaimRun) -> None:
        self.runs_path.parent.mkdir(parents=True, exist_ok=True)
        _append_jsonl(self.runs_path, [run])


def stratified_sample(study_types: Mapping[str, str], n: int, seed: int) -> list[str]:
    """A fixed random sample of n papers: one per study type first (the largest types when n
    is smaller than the number of types), the rest in proportion to each type's size."""
    strata: dict[str, list[str]] = defaultdict(list)
    for pmid in sorted(study_types):
        strata[study_types[pmid]].append(pmid)
    if n >= len(study_types):
        return sorted(study_types)
    rng = random.Random(seed)
    names = sorted(strata)
    for name in names:
        rng.shuffle(strata[name])

    by_size = sorted(names, key=lambda name: (-len(strata[name]), name))
    allocation = {name: 0 for name in names}
    for name in by_size[:n]:
        allocation[name] = 1
    remaining = n - sum(allocation.values())
    while remaining > 0:
        open_names = [name for name in names if allocation[name] < len(strata[name])]
        weight = sum(len(strata[name]) for name in open_names)
        shares = {name: remaining * len(strata[name]) / weight for name in open_names}
        for name in open_names:
            take = min(int(shares[name]), len(strata[name]) - allocation[name])
            allocation[name] += take
            remaining -= take
        by_remainder = sorted(open_names, key=lambda name: (int(shares[name]) - shares[name], name))
        for name in by_remainder:
            if remaining == 0:
                break
            if allocation[name] < len(strata[name]):
                allocation[name] += 1
                remaining -= 1
    return sorted(pmid for name in names for pmid in strata[name][: allocation[name]])


def choose_papers(
    study_types: Mapping[str, str],
    finished: set[str],
    limit: int | None,
    seed: int | None,
    order: Sequence[str] | None = None,
    requested: Sequence[str] | None = None,
) -> list[str]:
    """Requested papers alone, in the order given; with a seed, a fixed stratified sample that
    includes finished papers, so the same sample can be resumed; otherwise the first unfinished
    papers in the given order, by PMID when none is given. Finished papers among those chosen
    are skipped later, as on any resume."""
    if requested:
        unknown = [pmid for pmid in requested if pmid not in study_types]
        if unknown:
            raise ValueError(f"not in the chunk store: {', '.join(unknown)}")
        return list(dict.fromkeys(requested))
    ordered = list(order) if order is not None else sorted(study_types)
    if limit is None:
        return ordered
    if seed is not None:
        return stratified_sample(study_types, limit, seed)
    return [pmid for pmid in ordered if pmid not in finished][:limit]


class RunStats(BaseModel):
    selected: int
    skipped: int
    processed: int
    failed: int
    removed_lines: int
    stopped_on_quota: bool = False
    daily_quota: bool = False


def run_extraction(
    extractor: ClaimExtractor,
    store: ChunkStore,
    files: ClaimFiles,
    pmids: Sequence[str],
    *,
    model: str,
    prompt_version: str,
    clock: Callable[[], float] = time.perf_counter,
    now: Callable[[], datetime] = lambda: datetime.now(UTC),
    max_quota_errors: int = MAX_CONSECUTIVE_QUOTA_ERRORS,
    sleep: Callable[[float], None] = time.sleep,
) -> RunStats:
    """Extracts claims for each unfinished paper. A per-minute limit is waited out and the
    paper tried again; a daily quota stops the run at once. A quota error that names neither
    stops the run after max_quota_errors papers in a row fail with it, since the rest would
    fail too until the quota resets."""
    removed = files.remove_unfinished()
    if removed:
        logger.info("Removed %d claim lines left by an interrupted run", removed)
    finished = files.finished(model, prompt_version)
    todo = [pmid for pmid in pmids if pmid not in finished]
    processed = failed = quota_errors = 0
    stopped_on_quota = daily_quota = False
    for number, pmid in enumerate(todo, start=1):
        paper = store.get_paper(pmid)
        if paper is None:
            raise SystemExit(f"PMID {pmid} is not in the chunk store")
        waits = 0
        while True:
            started = clock()
            try:
                extraction = extractor.extract(
                    paper, store.get_sentences(pmid), store.get_entities(pmid)
                )
                error = None
            except RateLimitError as limited:
                if waits < MAX_RATE_LIMIT_WAITS:
                    waits += 1
                    delay = limited.retry_after or DEFAULT_RATE_LIMIT_WAIT
                    logger.info(
                        "[%d/%d] %s: per-minute limit, waiting %.0f s",
                        number,
                        len(todo),
                        pmid,
                        delay,
                    )
                    sleep(delay)
                    continue
                error = limited
            except (LLMError, ExtractionError) as failure:
                error = failure
            break
        if error is not None:
            failed += 1
            seconds = clock() - started
            logger.warning("[%d/%d] %s failed: %s", number, len(todo), pmid, error)
            files.record_failure(
                ClaimRun(
                    pmid=pmid,
                    model=model,
                    prompt_version=prompt_version,
                    status="failed",
                    error=str(error),
                    seconds=seconds,
                    finished_at=now(),
                )
            )
            if isinstance(error, DailyQuotaError):
                stopped_on_quota = daily_quota = True
                break
            is_quota = isinstance(error, LLMError) and error.status_code == QUOTA_STATUS
            quota_errors = quota_errors + 1 if is_quota else 0
            if quota_errors >= max_quota_errors:
                stopped_on_quota = True
                break
            continue
        quota_errors = 0
        seconds = clock() - started
        processed += 1
        files.record_success(
            extraction,
            ClaimRun(
                pmid=pmid,
                model=model,
                prompt_version=prompt_version,
                status="ok",
                claims=len(extraction.claims),
                rejected=len(extraction.rejected),
                sentences_sent=extraction.sentences_sent,
                input_tokens=extraction.input_tokens,
                output_tokens=extraction.output_tokens,
                seconds=seconds,
                finished_at=now(),
            ),
        )
        logger.info(
            "[%d/%d] %s: %d kept, %d rejected, %.1f s",
            number,
            len(todo),
            pmid,
            len(extraction.claims),
            len(extraction.rejected),
            seconds,
        )
    return RunStats(
        selected=len(pmids),
        skipped=len(pmids) - len(todo),
        processed=processed,
        failed=failed,
        removed_lines=removed,
        stopped_on_quota=stopped_on_quota,
        daily_quota=daily_quota,
    )


class Summary(BaseModel):
    model: str
    prompt_version: str
    papers: int
    finished: int
    unfinished: int
    claims: int
    rejected: int
    rejected_by_reason: dict[str, int]
    claims_per_paper_median: float
    claims_per_paper_max: int
    claim_types: dict[str, int]
    directions: dict[str, int]
    subjects_linked: float
    outcomes_linked: float
    seconds_per_paper: float
    input_tokens: int
    output_tokens: int


def summarize(files: ClaimFiles, pmids: Sequence[str], model: str, prompt_version: str) -> Summary:
    """Totals over the selected papers for one model and prompt, including earlier runs."""
    selected = set(pmids)

    def matches(pmid: str, record_model: str, record_prompt: str) -> bool:
        return pmid in selected and (record_model, record_prompt) == (model, prompt_version)

    runs = [
        r for r in files.runs() if r.status == "ok" and matches(r.pmid, r.model, r.prompt_version)
    ]
    claims = [c for c in files.claims() if matches(c.pmid, c.meta.model, c.meta.prompt_version)]
    rejected = [r for r in files.rejected() if matches(r.pmid, r.meta.model, r.meta.prompt_version)]
    per_paper = Counter(c.pmid for c in claims)
    counts = [per_paper[r.pmid] for r in runs]
    linked = len(claims) or 1
    return Summary(
        model=model,
        prompt_version=prompt_version,
        papers=len(selected),
        finished=len(runs),
        unfinished=len(selected) - len(runs),
        claims=len(claims),
        rejected=len(rejected),
        rejected_by_reason=dict(Counter(r.reason for r in rejected).most_common()),
        claims_per_paper_median=statistics.median(counts) if counts else 0.0,
        claims_per_paper_max=max(counts, default=0),
        claim_types=dict(Counter(c.claim_type for c in claims).most_common()),
        directions=dict(Counter(c.direction for c in claims).most_common()),
        subjects_linked=sum(c.subject_entity is not None for c in claims) / linked,
        outcomes_linked=sum(c.outcome_entity is not None for c in claims) / linked,
        seconds_per_paper=statistics.fmean(r.seconds for r in runs) if runs else 0.0,
        input_tokens=sum(r.input_tokens for r in runs),
        output_tokens=sum(r.output_tokens for r in runs),
    )


def _counts(counts: Mapping[str, int]) -> str:
    return ", ".join(f"{name} {count}" for name, count in counts.items()) or "none"


def format_summary(stats: RunStats, summary: Summary) -> str:
    finished = summary.finished or 1
    lines = [
        f"Model {summary.model}, prompt {summary.prompt_version}",
        f"This run: {stats.processed} papers extracted, {stats.failed} failed, "
        f"{stats.skipped} already finished",
        f"Papers: {summary.papers} selected, {summary.finished} finished, "
        f"{summary.unfinished} unfinished",
        f"Claims kept: {summary.claims}",
        f"Claims rejected: {summary.rejected} ({_counts(summary.rejected_by_reason)})",
        f"Claims per paper: median {summary.claims_per_paper_median:g}, "
        f"max {summary.claims_per_paper_max}",
        f"Claim types: {_counts(summary.claim_types)}",
        f"Directions: {_counts(summary.directions)}",
        f"Linked to an entity: subjects {summary.subjects_linked:.0%}, "
        f"outcomes {summary.outcomes_linked:.0%}",
        f"Seconds per paper: {summary.seconds_per_paper:.1f}",
        f"Tokens: {summary.input_tokens:,} input, {summary.output_tokens:,} output "
        f"({summary.input_tokens // finished:,} and {summary.output_tokens // finished:,} "
        "per paper)",
    ]
    return "\n".join(lines)


def build_client(settings: Settings, provider: Provider) -> LLMClient:
    extraction = settings.model_copy(
        update={"llm_read_timeout": settings.extraction_llm_read_timeout}
    )
    return LLMClient(extraction, provider=provider)


def parse_args(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Extract verified claims from abstracts.")
    parser.add_argument("--condition", required=True, help="key in config/conditions.yaml")
    parser.add_argument(
        "--provider",
        choices=("ollama", "gemini"),
        help="LLM provider; defaults to EXTRACTION_LLM_PROVIDER",
    )
    parser.add_argument("--limit", type=int, help="process at most this many papers")
    parser.add_argument(
        "--sample-seed",
        type=int,
        help="with --limit, take a fixed random sample stratified by study type",
    )
    parser.add_argument(
        "--order",
        choices=("pmid", "tier"),
        default="pmid",
        help="order of unfinished papers: by PMID, or by tier with the newest first in each",
    )
    parser.add_argument(
        "--pmids",
        type=pmid_list,
        help="comma-separated PMIDs to extract on their own, before a full run",
    )
    args = parser.parse_args(argv)
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be at least 1")
    if args.sample_seed is not None and args.limit is None:
        parser.error("--sample-seed needs --limit")
    if args.sample_seed is not None and args.order == "tier":
        parser.error("--sample-seed cannot be combined with --order tier")
    if args.pmids and (args.limit is not None or args.order == "tier"):
        parser.error("--pmids cannot be combined with --limit, --sample-seed or --order tier")
    return args


def pmid_list(value: str) -> list[str]:
    pmids = [token.strip() for token in value.split(",") if token.strip()]
    if not pmids or not all(pmid.isdigit() for pmid in pmids):
        raise argparse.ArgumentTypeError(f"expected comma-separated PMIDs, got {value!r}")
    return pmids


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(message)s")
    # Run with -m, this module's logger is "__main__", outside the project loggers.
    for name in (*PROJECT_LOGGERS, __name__):
        logging.getLogger(name).setLevel(logging.INFO)
    settings = get_settings()
    provider: Provider = args.provider or settings.extraction_llm_provider

    directory = PROCESSED_DIR / args.condition
    store_path = directory / STORE_FILENAME
    if not store_path.exists():
        raise SystemExit(
            f"{display_path(store_path)} not found: run "
            f"python -m ingestion.s04_build_store --condition {args.condition} first"
        )
    try:
        client = build_client(settings, provider)
    except LLMError as error:
        raise SystemExit(str(error)) from error
    prompt = load_prompt(PROMPT_NAME, settings.extraction_prompt_version)
    files = ClaimFiles(directory)

    with ChunkStore(store_path) as store:
        finished = files.finished(client.model, prompt.id)
        order = store.pmids_by_tier() if args.order == "tier" else None
        try:
            pmids = choose_papers(
                store.study_types(), finished, args.limit, args.sample_seed, order, args.pmids
            )
        except ValueError as error:
            raise SystemExit(str(error)) from None
        stats = run_extraction(
            ClaimExtractor(client, prompt),
            store,
            files,
            pmids,
            model=client.model,
            prompt_version=prompt.id,
        )
    print(format_summary(stats, summarize(files, pmids, client.model, prompt.id)))
    if stats.daily_quota:
        print(
            "Stopped on the provider's daily quota (HTTP 429). Finished papers are kept; re-run "
            "after the quota resets to continue."
        )
    elif stats.stopped_on_quota:
        print(
            f"Stopped after {MAX_CONSECUTIVE_QUOTA_ERRORS} quota errors (HTTP 429) in a row: "
            "the provider quota is exhausted. Finished papers are kept; re-run later to continue."
        )
    return 1 if stats.failed else 0


if __name__ == "__main__":
    sys.exit(main())
