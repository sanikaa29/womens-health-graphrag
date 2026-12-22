import re
from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
from itertools import combinations
from typing import Any, Literal

from pydantic import BaseModel

from backend.config import GradingConfig
from backend.graph.grading import Stance, WeightedStance, grade_finding, stance_weight

type Row = dict[str, Any]
LinkKind = Literal["opposite", "null_vs_effect"]

_RESULT_SECTION = re.compile(r"RESULT|SYNTHESIS|FINDING", re.IGNORECASE)
STANCE_LABELS: dict[Stance, str] = {1: "+1", 0: "0", -1: "-1", "mixed": "mixed"}


def representative_order(claim: Row) -> tuple[bool, bool, bool, int, str]:
    """Sort key that puts first the claim best suited to stand for a paper: from a results
    section, with significance stated, with an effect size, earliest in the abstract."""
    return (
        not _RESULT_SECTION.search(claim.get("section") or ""),
        claim["significant"] is None,
        claim["effect_size"] is None,
        claim.get("position") or 0,
        claim["claim_id"],
    )


def collapse(polarities: Iterable[int]) -> Stance:
    """One stance per paper: the polarity its claims share, or mixed when they disagree, as
    when a paper reports an effect in one subgroup and none in another."""
    distinct = set(polarities)
    if len(distinct) == 1:
        value = distinct.pop()
        if value in (1, 0, -1):
            return value  # type: ignore[return-value]
    return "mixed"


def link_kind(first: Stance, second: Stance) -> tuple[str, LinkKind | None] | None:
    if first == "mixed" or second == "mixed":
        return None
    if first == second:
        return ("SUPPORTS", None)
    if 0 in (first, second):
        return ("CONTRADICTS", "null_vs_effect")
    return ("CONTRADICTS", "opposite")


class FindingRows(BaseModel):
    findings: list[Row]
    stances: list[Row]
    supports: list[Row]
    contradicts: list[Row]


def finding_id(condition: str, key: str) -> str:
    # Concepts are shared across conditions, so the same key can be a finding in each.
    return f"{condition}:{key}"


def build_findings(
    claims: Sequence[Row],
    study_types: Mapping[str, str],
    weights: Mapping[str, float],
    config: GradingConfig,
    condition: str,
) -> FindingRows:
    """Findings from claim rows that carry finding_id, canonical_finding_key and the
    canonical subject, outcome and comparator keys."""
    grouped: dict[str, dict[str, list[Row]]] = defaultdict(lambda: defaultdict(list))
    for claim in claims:
        grouped[claim["finding_id"]][claim["pmid"]].append(claim)

    findings: list[Row] = []
    stances: list[Row] = []
    supports: list[Row] = []
    contradicts: list[Row] = []
    for fid in sorted(grouped):
        papers = grouped[fid]
        weighted: list[WeightedStance] = []
        chosen: dict[str, tuple[Stance, str]] = {}
        for pmid in sorted(papers):
            paper_claims = papers[pmid]
            stance = collapse(c["polarity"] for c in paper_claims)
            representative = min(paper_claims, key=representative_order)
            stated = any(c["significant"] is not None for c in paper_claims)
            study_weight = weights.get(study_types[pmid], weights["default"])
            weight = stance_weight(study_weight, stated, config)
            weighted.append(WeightedStance(stance, weight))
            chosen[pmid] = (stance, representative["claim_id"])
            stances.append(
                {
                    "finding_id": fid,
                    "pmid": pmid,
                    "stance": STANCE_LABELS[stance],
                    "polarity": None if stance == "mixed" else stance,
                    "weight": round(weight, 4),
                    "significance_stated": stated,
                    "claims": len(paper_claims),
                    "representative": representative["claim_id"],
                }
            )
        for first, second in combinations(sorted(chosen), 2):
            (stance_a, claim_a), (stance_b, claim_b) = chosen[first], chosen[second]
            link = link_kind(stance_a, stance_b)
            if link is None:
                continue
            source, target = sorted((claim_a, claim_b))
            row = {"source": source, "target": target, "finding_id": fid, "kind": link[1]}
            (supports if link[0] == "SUPPORTS" else contradicts).append(row)

        first_claim = next(iter(papers.values()))[0]
        grade = grade_finding(weighted, config)
        findings.append(
            {
                "finding_id": fid,
                "key": first_claim["canonical_finding_key"],
                "condition": condition,
                "claim_type": first_claim["claim_type"],
                "subject_key": first_claim["canonical_subject_key"],
                "outcome_key": first_claim["canonical_outcome_key"],
                "comparator_key": first_claim["canonical_comparator_key"],
                "papers": len(papers),
                "claims": sum(len(c) for c in papers.values()),
                **grade.model_dump(),
            }
        )
    return FindingRows(
        findings=findings, stances=stances, supports=supports, contradicts=contradicts
    )
