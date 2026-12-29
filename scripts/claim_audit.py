import argparse
import logging
import random
import sys
from collections.abc import Callable, Sequence
from pathlib import Path

from pydantic import BaseModel

from backend.claims.models import Claim
from backend.config import PROCESSED_DIR, Settings, get_settings, load_claim_corrections
from backend.evaluation.judge import JudgeError
from backend.graph.corrections import DROP, CorrectionResult, apply_corrections
from backend.graph.loader import read_finished_claims
from backend.prompts.loader import Prompt, load_prompt

logger = logging.getLogger(__name__)

SAMPLE_SIZE = 100
SEED = 51
HAND_CHECK_SIZE = 20
PROMPT_VERSION = "v1"


class ClaimVerdict(BaseModel):
    """Field order matters: the judge explains before it decides."""

    reason: str
    direction_matches: bool
    significance_matches: bool


class AuditRow(BaseModel):
    claim: Claim
    verdict: ClaimVerdict | None
    corrected: bool = False
    error: str = ""

    @property
    def agrees(self) -> bool:
        return (
            self.verdict is not None
            and self.verdict.direction_matches
            and self.verdict.significance_matches
        )


Check = Callable[[Claim], ClaimVerdict]


def sample_claims(claims: Sequence[Claim], size: int, seed: int) -> list[Claim]:
    """The same claims for the same seed and claim set, whatever order they were read in."""
    ordered = sorted(claims, key=lambda c: c.claim_id)
    return random.Random(seed).sample(ordered, min(size, len(ordered)))


def claim_message(prompt: Prompt, claim: Claim) -> str:
    fields = [
        f"Quote: {claim.quote}",
        f"Claim type: {claim.claim_type}",
        f"Subject: {claim.subject}",
        f"Comparator: {claim.comparator or 'none'}",
        f"Outcome: {claim.outcome}",
        f"Population: {claim.population}",
        f"Direction: {claim.direction}",
        f"Significant: {'null' if claim.significant is None else str(claim.significant).lower()}",
    ]
    return f"{prompt.text}\n\nClaim:\n" + "\n".join(fields)


def audit(claims: Sequence[Claim], check: Check, corrected: frozenset[str]) -> list[AuditRow]:
    rows = []
    for number, claim in enumerate(claims, start=1):
        try:
            verdict: ClaimVerdict | None = check(claim)
            error = ""
        except JudgeError as failure:
            verdict, error = None, str(failure)
        rows.append(
            AuditRow(
                claim=claim, verdict=verdict, corrected=claim.claim_id in corrected, error=error
            )
        )
        if number % 10 == 0:
            logger.info("checked %d of %d claims", number, len(claims))
    return rows


def _share(count: int, total: int) -> str:
    return f"{count} of {total} ({count / total:.0%})" if total else "0 of 0"


def _flags(row: AuditRow) -> str:
    if row.verdict is None:
        return f"judge failed: {row.error}"
    wrong = [
        name
        for name, ok in (
            ("direction", row.verdict.direction_matches),
            ("significance", row.verdict.significance_matches),
        )
        if not ok
    ]
    return " and ".join(wrong) + " questioned"


def _label(claim: Claim) -> str:
    versus = f" vs {claim.comparator}" if claim.comparator else ""
    return f"{claim.subject}{versus} -> {claim.outcome}"


def _significant(claim: Claim) -> str:
    return "null" if claim.significant is None else str(claim.significant).lower()


def _claim_line(claim: Claim) -> str:
    return (
        f"- Claim: {claim.claim_type}, direction {claim.direction}, significant "
        f"{_significant(claim)}, population {claim.population}"
        + (f", effect size {claim.effect_size}" if claim.effect_size else "")
    )


def hand_check_sample(rows: Sequence[AuditRow], size: int, seed: int) -> list[AuditRow]:
    """A fixed sample of the claims the judge agreed with, to measure how often it agrees with
    a wrong claim."""
    agreed = sorted((r for r in rows if r.agrees), key=lambda r: r.claim.claim_id)
    return random.Random(seed).sample(agreed, min(size, len(agreed)))


def audit_markdown(
    rows: Sequence[AuditRow],
    judge: str,
    seed: int,
    total: int,
    dropped: Sequence[CorrectionResult] = (),
    hand_check: int = HAND_CHECK_SIZE,
) -> str:
    judged = [r for r in rows if r.verdict is not None]
    direction = sum(r.verdict.direction_matches for r in judged if r.verdict)
    significance = sum(r.verdict.significance_matches for r in judged if r.verdict)
    flagged = [r for r in rows if not r.agrees]
    lines = [
        "# Claim audit",
        "",
        f"{judge} checked {len(rows)} claims sampled at random (seed {seed}) from the "
        f"{total:,} extracted claims, asking whether each claim's direction and significance "
        "match its quote. The sample is drawn before review, so reviewed fixes do not change "
        "it; the judge sees each claim as the graph holds it. This is for review: it changes no "
        "claim. Reviewed fixes go in config/claim_corrections.yaml.",
        "",
        f"- Direction and significance both agree: {_share(len(rows) - len(flagged), len(rows))}",
        f"- Direction agrees: {_share(direction, len(judged))}",
        f"- Significance agrees: {_share(significance, len(judged))}",
        f"- Judge failures: {len(rows) - len(judged)}",
        "",
        f"## Flagged claims ({len(flagged)})",
        "",
    ]
    for row in flagged:
        claim = row.claim
        lines += [
            f"### {claim.claim_id}: {_label(claim)}",
            "",
            f"- Flag: {_flags(row)}" + (" (already corrected)" if row.corrected else ""),
            _claim_line(claim),
            f'- Quote: "{claim.quote}"',
            f"- Judge: {row.verdict.reason if row.verdict else row.error}",
            "- [ ] The claim is wrong; correction added",
            "",
        ]
    if dropped:
        lines += [f"## Dropped after review ({len(dropped)})", ""]
        lines += [f"- {d.claim_id}: {d.reason}" for d in dropped]
        lines += [""]
    checks = hand_check_sample(rows, hand_check, seed)
    lines += [
        f"## Hand check of claims the judge agreed with ({len(checks)})",
        "",
        f"Chosen at random (seed {seed}) from the claims the judge agreed with, to check by "
        "hand how often it agrees with a wrong claim.",
        "",
    ]
    for row in checks:
        claim = row.claim
        lines += [
            f"### {claim.claim_id}: {_label(claim)}",
            "",
            _claim_line(claim) + (" (corrected)" if row.corrected else ""),
            f'- Quote: "{claim.quote}"',
            "- [ ] The claim is correct",
            "",
        ]
    lines += [f"## Claims the judge agreed with ({len(rows) - len(flagged)})", ""]
    lines += [
        f"- {r.claim.claim_id}: {_label(r.claim)}: {r.claim.direction}, significant "
        f"{_significant(r.claim)}"
        for r in rows
        if r.agrees
    ]
    return "\n".join(lines) + "\n"


def build_check(settings: Settings) -> tuple[Check, str]:
    from backend.evaluation.judge import build_judge

    judge = build_judge(settings)
    judge.metric = "claim_audit"
    prompt = load_prompt("judge_claim", PROMPT_VERSION)

    def check(claim: Claim) -> ClaimVerdict:
        return judge.generate(claim_message(prompt, claim), ClaimVerdict)

    return check, f"{judge.model} ({prompt.id})"


def main(argv: Sequence[str] | None = None) -> int:
    from ingestion.s06_extract_claims import CLAIMS_FILENAME, PROMPT_NAME, RUNS_FILENAME
    from ingestion.s07_build_graph import extraction_model

    parser = argparse.ArgumentParser(description="Audit a random sample of extracted claims.")
    parser.add_argument("--condition", default="pcos")
    parser.add_argument("--size", type=int, default=SAMPLE_SIZE)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.WARNING, format="%(message)s")
    logger.setLevel(logging.INFO)

    settings = get_settings()
    directory = PROCESSED_DIR / args.condition
    prompt_version = f"{PROMPT_NAME}_{settings.extraction_prompt_version}"
    finished = read_finished_claims(
        directory / CLAIMS_FILENAME,
        directory / RUNS_FILENAME,
        extraction_model(settings),
        prompt_version,
    )
    # Sampled as extracted, then judged as the graph holds them.
    sample = sample_claims(finished.claims, args.size, args.seed)
    claims, results = apply_corrections(sample, load_claim_corrections())
    applied = [r for r in results if r.applied]
    dropped = [r for r in applied if r.field == DROP]
    corrected = frozenset(r.claim_id for r in applied if r.field != DROP)
    check, judge = build_check(settings)
    rows = audit(claims, check, corrected)
    out = args.out or directory / "claim_audit.md"
    text = audit_markdown(rows, judge, args.seed, len(finished.claims), dropped)
    out.write_text(text, encoding="utf-8")
    agreed = sum(r.agrees for r in rows)
    print(f"Wrote {out}: {agreed} of {len(rows)} claims agreed ({agreed / len(rows):.0%})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
