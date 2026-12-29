import pytest

from backend.evaluation.bootstrap import mean_interval, paired_difference, resample_ids

IDS = [f"q{i:02d}" for i in range(1, 21)]


def test_resamples_are_repeatable_and_draw_from_the_questions() -> None:
    first = resample_ids(IDS, resamples=50, seed=7)
    assert first == resample_ids(list(reversed(IDS)), resamples=50, seed=7)
    assert first != resample_ids(IDS, resamples=50, seed=8)
    assert len(first) == 50
    assert all(len(draw) == len(IDS) and set(draw) <= set(IDS) for draw in first)


def test_the_interval_holds_the_mean_and_narrows_with_less_spread() -> None:
    draws = resample_ids(IDS)
    spread = mean_interval({q: float(i % 2) for i, q in enumerate(IDS)}, draws)
    assert spread.estimate == pytest.approx(0.5)
    assert spread.low is not None and spread.high is not None
    assert spread.low < 0.5 < spread.high
    assert spread.count == 20
    constant = mean_interval(dict.fromkeys(IDS, 0.8), draws)
    assert (constant.low, constant.estimate, constant.high) == pytest.approx((0.8, 0.8, 0.8))


def test_missing_values_are_left_out_of_every_mean() -> None:
    values: dict[str, float | None] = {q: 1.0 for q in IDS[:10]} | dict.fromkeys(IDS[10:])
    values[IDS[0]] = float("nan")
    interval = mean_interval(values, resample_ids(IDS))
    assert interval.count == 9
    assert (interval.low, interval.estimate, interval.high) == pytest.approx((1.0, 1.0, 1.0))


def test_no_values_give_no_interval() -> None:
    interval = mean_interval(dict.fromkeys(IDS), resample_ids(IDS))
    assert (interval.estimate, interval.low, interval.high, interval.count) == (
        None,
        None,
        None,
        0,
    )


def test_a_paired_difference_cancels_what_the_questions_share() -> None:
    # Scores vary widely across questions, but one pipeline is always 0.1 higher: pairing by
    # question removes the spread, so the interval is exactly the shift.
    baseline = {q: i / 20 for i, q in enumerate(IDS)}
    shifted = {q: v + 0.1 for q, v in baseline.items()}
    draws = resample_ids(IDS)
    difference = paired_difference(shifted, baseline, draws)
    assert (difference.low, difference.estimate, difference.high) == pytest.approx((0.1, 0.1, 0.1))
    unpaired = mean_interval(shifted, draws)
    assert unpaired.high is not None and unpaired.low is not None
    assert unpaired.high - unpaired.low > 0.2


def test_a_paired_difference_uses_only_questions_both_pipelines_scored() -> None:
    first: dict[str, float | None] = {"q01": 1.0, "q02": 0.5, "q03": None}
    second: dict[str, float | None] = {"q01": 0.5, "q02": None, "q03": 0.0, "q04": 1.0}
    difference = paired_difference(first, second, resample_ids(["q01", "q02", "q03", "q04"]))
    assert difference.count == 1
    assert difference.estimate == pytest.approx(0.5)
