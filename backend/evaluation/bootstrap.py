import random
from collections.abc import Mapping, Sequence

import numpy as np
from pydantic import BaseModel

BOOTSTRAP_RESAMPLES = 1000
BOOTSTRAP_SEED = 51
CONFIDENCE = 0.95

# Question id to the value one pipeline scored on it; None where the metric does not apply.
Values = Mapping[str, float | None]


class Interval(BaseModel):
    """A mean over questions with a percentile bootstrap interval."""

    estimate: float | None
    low: float | None
    high: float | None
    count: int


def resample_ids(
    ids: Sequence[str], resamples: int = BOOTSTRAP_RESAMPLES, seed: int = BOOTSTRAP_SEED
) -> list[list[str]]:
    """Resamples of the questions drawn with replacement, shared by every metric and pipeline so
    that paired differences compare the same questions."""
    rng = random.Random(seed)
    ordered = sorted(ids)
    return [rng.choices(ordered, k=len(ordered)) for _ in range(resamples)]


def _interval(
    values: Mapping[str, float], resamples: Sequence[Sequence[str]], confidence: float
) -> Interval:
    if not values:
        return Interval(estimate=None, low=None, high=None, count=0)
    means = []
    for draw in resamples:
        present = [values[i] for i in draw if i in values]
        # A draw holding none of the questions with a value has no mean and is skipped.
        if present:
            means.append(float(np.mean(present)))
    tail = (1 - confidence) / 2 * 100
    return Interval(
        estimate=float(np.mean(list(values.values()))),
        low=float(np.percentile(means, tail)),
        high=float(np.percentile(means, 100 - tail)),
        count=len(values),
    )


def _present(values: Values) -> dict[str, float]:
    return {i: v for i, v in values.items() if v is not None and not np.isnan(v)}


def mean_interval(
    values: Values, resamples: Sequence[Sequence[str]], confidence: float = CONFIDENCE
) -> Interval:
    return _interval(_present(values), resamples, confidence)


def paired_difference(
    values: Values,
    baseline: Values,
    resamples: Sequence[Sequence[str]],
    confidence: float = CONFIDENCE,
) -> Interval:
    """Mean of values minus baseline over the questions both pipelines have a value for."""
    first, second = _present(values), _present(baseline)
    differences = {i: first[i] - second[i] for i in sorted(first.keys() & second.keys())}
    return _interval(differences, resamples, confidence)
