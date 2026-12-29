"""Compares one pipeline across two evaluation runs on the same questions: the mean of each
metric in both runs with bootstrap intervals, and the paired difference.

    python -m scripts.compare_runs results/eval_2026-12-27 results/eval_v2 --pipeline agent
"""

import argparse
import csv
import sys
from collections.abc import Sequence
from pathlib import Path

import numpy as np
from pydantic import BaseModel

from backend.evaluation.bootstrap import (
    BOOTSTRAP_RESAMPLES,
    BOOTSTRAP_SEED,
    Interval,
    mean_interval,
    paired_difference,
    resample_ids,
)
from backend.evaluation.report import CONTRADICTION_RECALL, INTERVAL_LABELS, INTERVAL_METRICS

Values = dict[str, float | None]


class MetricComparison(BaseModel):
    metric: str
    before: Interval
    after: Interval
    difference: Interval

    @property
    def supported(self) -> bool:
        """The interval of the difference excludes zero."""
        low, high = self.difference.low, self.difference.high
        return low is not None and high is not None and (low > 0 or high < 0)


class Comparison(BaseModel):
    pipeline: str
    questions: int
    metrics: list[MetricComparison]
    abstained_answerable: tuple[int, int]
    abstained_unanswerable: tuple[int, int]
    # Median and 95th percentile latency per answer in seconds, before and after.
    latency_median: tuple[float, float]
    latency_p95: tuple[float, float]


def read_rows(run: Path, pipeline: str) -> dict[str, dict[str, str]]:
    with (run / "per_question.csv").open() as handle:
        return {r["question_id"]: r for r in csv.DictReader(handle) if r["pipeline"] == pipeline}


def metric_values(rows: dict[str, dict[str, str]], metric: str) -> Values:
    if metric == CONTRADICTION_RECALL:
        return {
            qid: float(r["cites_both_sides"] == "True")
            for qid, r in rows.items()
            if r["type"] == "contested"
        }
    return {qid: float(r[metric]) if r[metric] else None for qid, r in rows.items()}


def abstentions(rows: dict[str, dict[str, str]], answerable: bool) -> int:
    return sum(
        r["abstained"] == "True"
        for r in rows.values()
        if (r["type"] != "unanswerable") == answerable
    )


def latency(rows: dict[str, dict[str, str]], percentile: float) -> float:
    return float(np.percentile([float(r["latency_ms"]) for r in rows.values()], percentile)) / 1000


def compare(
    before: dict[str, dict[str, str]],
    after: dict[str, dict[str, str]],
    pipeline: str,
    resamples: int = BOOTSTRAP_RESAMPLES,
    seed: int = BOOTSTRAP_SEED,
) -> Comparison:
    if before.keys() != after.keys():
        raise ValueError("the runs answered different questions")
    draws = resample_ids(list(before), resamples, seed)
    metrics = []
    for metric in INTERVAL_METRICS:
        old, new = metric_values(before, metric), metric_values(after, metric)
        metrics.append(
            MetricComparison(
                metric=metric,
                before=mean_interval(old, draws),
                after=mean_interval(new, draws),
                difference=paired_difference(new, old, draws),
            )
        )
    return Comparison(
        pipeline=pipeline,
        questions=len(before),
        metrics=metrics,
        abstained_answerable=(abstentions(before, True), abstentions(after, True)),
        abstained_unanswerable=(abstentions(before, False), abstentions(after, False)),
        latency_median=(latency(before, 50), latency(after, 50)),
        latency_p95=(latency(before, 95), latency(after, 95)),
    )


def _cell(interval: Interval, signed: bool = False) -> str:
    if interval.estimate is None:
        return "-"
    sign = "+" if signed else ""
    return (
        f"{interval.estimate:{sign}.2f} [{interval.low:{sign}.2f}, {interval.high:{sign}.2f}]"
        f" ({interval.count})"
    )


def format_comparison(comparison: Comparison, labels: tuple[str, str]) -> str:
    lines = [
        f"| Metric ({comparison.pipeline}, {comparison.questions} questions) "
        f"| {labels[0]} | {labels[1]} | Difference | Interval excludes 0 |",
        "|---|---|---|---|---|",
    ]
    for row in comparison.metrics:
        lines.append(
            f"| {INTERVAL_LABELS[row.metric]} | {_cell(row.before)} | {_cell(row.after)} "
            f"| {_cell(row.difference, signed=True)} | {'yes' if row.supported else 'no'} |"
        )
    answerable = comparison.abstained_answerable
    unanswerable = comparison.abstained_unanswerable
    lines += [
        "",
        f"Abstained on answerable questions: {answerable[0]} -> {answerable[1]}",
        f"Abstained on unanswerable questions: {unanswerable[0]} -> {unanswerable[1]}",
        "Latency per answer, median: "
        f"{comparison.latency_median[0]:.1f} s -> {comparison.latency_median[1]:.1f} s",
        "Latency per answer, 95th percentile: "
        f"{comparison.latency_p95[0]:.1f} s -> {comparison.latency_p95[1]:.1f} s",
    ]
    return "\n".join(lines)


def parse_args(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("before", type=Path)
    parser.add_argument("after", type=Path)
    parser.add_argument("--pipeline", default="agent")
    parser.add_argument("--labels", nargs=2, default=("before", "after"))
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    comparison = compare(
        read_rows(args.before, args.pipeline), read_rows(args.after, args.pipeline), args.pipeline
    )
    print(format_comparison(comparison, tuple(args.labels)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
