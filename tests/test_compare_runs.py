import csv
from pathlib import Path

import pytest

from backend.evaluation.report import ALL_METRICS
from scripts.compare_runs import compare, format_comparison, read_rows

COLUMNS = [
    "question_id",
    "type",
    "pipeline",
    "abstained",
    "cites_both_sides",
    "latency_ms",
    *ALL_METRICS,
]


def write_run(
    path: Path, faithfulness: list[float], both_sides: list[bool], latency_ms: int = 1000
) -> Path:
    path.mkdir()
    with (path / "per_question.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, COLUMNS, restval="")
        writer.writeheader()
        for i, value in enumerate(faithfulness):
            writer.writerow(
                {
                    "question_id": f"q{i:02}",
                    "type": "fact",
                    "pipeline": "agent",
                    "abstained": "False",
                    "latency_ms": latency_ms,
                    "faithfulness": value,
                }
            )
        for i, cited in enumerate(both_sides):
            writer.writerow(
                {
                    "question_id": f"c{i:02}",
                    "type": "contested",
                    "pipeline": "agent",
                    "abstained": "False",
                    "latency_ms": latency_ms,
                    "cites_both_sides": str(cited),
                }
            )
        writer.writerow(
            {
                "question_id": "u00",
                "type": "unanswerable",
                "pipeline": "agent",
                "abstained": "True",
                "latency_ms": latency_ms,
            }
        )
        writer.writerow({"question_id": "q00", "type": "fact", "pipeline": "vector"})
    return path


def test_a_consistent_gain_is_supported(tmp_path: Path) -> None:
    before = read_rows(write_run(tmp_path / "a", [0.5] * 10, [True, False]), "agent")
    after = read_rows(write_run(tmp_path / "b", [0.8] * 10, [True, True], 2000), "agent")

    comparison = compare(before, after, "agent")
    rows = {row.metric: row for row in comparison.metrics}

    assert rows["faithfulness"].difference.estimate == pytest.approx(0.3)
    assert rows["faithfulness"].supported
    assert rows["contradiction_recall"].before.estimate == 0.5
    assert rows["context_recall"].difference.estimate is None
    assert comparison.abstained_unanswerable == (1, 1)
    assert comparison.latency_median == (1.0, 2.0)
    assert "| Faithfulness | 0.50" in format_comparison(comparison, ("v1", "v2"))


def test_runs_on_different_questions_are_refused(tmp_path: Path) -> None:
    before = read_rows(write_run(tmp_path / "a", [0.5] * 3, []), "agent")
    after = read_rows(write_run(tmp_path / "b", [0.5] * 4, []), "agent")
    with pytest.raises(ValueError):
        compare(before, after, "agent")
