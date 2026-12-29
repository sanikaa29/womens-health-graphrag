from pathlib import Path

import pytest

from backend.evaluation.report import write_report
from backend.evaluation.results import (
    InvalidRunNameError,
    RunNotFoundError,
    RunUnreadableError,
    list_runs,
    load_run,
    run_dir,
)
from tests.test_eval_report import COVERAGE, SETTINGS, decisions, rows


def write_run(results: Path, name: str, date: str) -> None:
    settings = SETTINGS.model_copy(update={"date": date})
    write_report(results / name, rows(), settings, decisions(), COVERAGE)


@pytest.mark.parametrize("name", ["..", "../x", "a/b", ".hidden", "", "a" * 101, "a..b"])
def test_only_plain_folder_names_under_results_can_be_read(tmp_path: Path, name: str) -> None:
    with pytest.raises(InvalidRunNameError):
        run_dir(tmp_path, name)


def test_runs_are_listed_newest_first_and_runs_without_summary_json_are_left_out(
    tmp_path: Path,
) -> None:
    write_run(tmp_path, "pilot_2026-12-24", "2026-12-24")
    write_run(tmp_path, "eval_2026-12-28", "2026-12-28")
    (tmp_path / "older").mkdir()
    (tmp_path / "broken").mkdir()
    (tmp_path / "broken" / "summary.json").write_text('{"settings": {}}')

    runs = list_runs(tmp_path)

    assert [run.name for run in runs] == ["eval_2026-12-28", "pilot_2026-12-24"]
    assert runs[0].pipelines == SETTINGS.pipelines
    assert list_runs(tmp_path / "missing") == []


def test_a_run_holds_its_summary_and_per_question_rows(tmp_path: Path) -> None:
    write_run(tmp_path, "pilot", "2026-12-24")

    run = load_run("pilot", tmp_path)

    assert run.summary.settings.date == "2026-12-24"
    assert len(run.per_question) == 6
    assert run.per_question[4]["status"] == "abstained"


def test_missing_and_unreadable_runs_are_told_apart(tmp_path: Path) -> None:
    (tmp_path / "broken").mkdir()
    (tmp_path / "broken" / "summary.json").write_text("not json")

    with pytest.raises(RunNotFoundError):
        load_run("absent", tmp_path)
    with pytest.raises(RunUnreadableError):
        load_run("broken", tmp_path)
