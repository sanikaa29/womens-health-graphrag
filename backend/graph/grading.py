from collections.abc import Iterable
from typing import Literal, NamedTuple

from pydantic import BaseModel

from backend.config import GradingConfig

Grade = Literal["High", "Moderate", "Low", "Conflicting"]
Stance = Literal[1, 0, -1, "mixed"]
# Ties between directions resolve the same way on every run: no effect first, then +1, then -1.
_DIRECTIONS: tuple[Literal[1, 0, -1], ...] = (0, 1, -1)


class WeightedStance(NamedTuple):
    stance: Stance
    weight: float


class FindingGrade(BaseModel):
    weight_positive: float
    weight_null: float
    weight_negative: float
    weight_mixed: float
    papers_positive: int
    papers_null: int
    papers_negative: int
    papers_mixed: int
    direction: Literal[1, 0, -1] | None
    agreement: float
    contested_weight: float
    grade: Grade


def stance_weight(study_weight: float, significance_stated: bool, config: GradingConfig) -> float:
    return study_weight * (1 + config.significance_bonus) if significance_stated else study_weight


def grade_finding(stances: Iterable[WeightedStance], config: GradingConfig) -> FindingGrade:
    """Agreement is the leading direction's share of the weight, where a mixed paper adds only
    its configured share to the total, so a paper whose own claims disagree dilutes agreement
    without counting as a full opposing paper. Below the agreement threshold the finding is
    Conflicting; above it, the leading direction's weight and paper count set the grade."""
    weights: dict[Stance, float] = {1: 0.0, 0: 0.0, -1: 0.0, "mixed": 0.0}
    papers: dict[Stance, int] = {1: 0, 0: 0, -1: 0, "mixed": 0}
    for stance, weight in stances:
        weights[stance] += weight
        papers[stance] += 1
    total = weights[1] + weights[0] + weights[-1] + config.mixed_share * weights["mixed"]
    direction = max(_DIRECTIONS, key=lambda d: (weights[d], -_DIRECTIONS.index(d)))
    leading = weights[direction]
    agreement = leading / total if total else 0.0
    grade: Grade
    if leading == 0 or agreement < config.agreement_threshold:
        grade = "Conflicting"
    elif leading >= config.high.min_weight and papers[direction] >= config.high.min_papers:
        grade = "High"
    elif leading >= config.moderate.min_weight and papers[direction] >= config.moderate.min_papers:
        grade = "Moderate"
    else:
        grade = "Low"
    return FindingGrade(
        weight_positive=round(weights[1], 4),
        weight_null=round(weights[0], 4),
        weight_negative=round(weights[-1], 4),
        weight_mixed=round(weights["mixed"], 4),
        papers_positive=papers[1],
        papers_null=papers[0],
        papers_negative=papers[-1],
        papers_mixed=papers["mixed"],
        direction=direction if leading else None,
        agreement=round(agreement, 4),
        contested_weight=round(total - leading, 4),
        grade=grade,
    )
