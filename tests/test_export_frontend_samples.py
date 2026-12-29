import json
import os
from pathlib import Path

from backend.evaluation.report import write_report
from scripts.export_frontend_samples import (
    cached_responses,
    export_evaluations,
    main,
    sample_queries,
)
from tests.eval_fakes import response
from tests.test_eval_report import COVERAGE, SETTINGS, decisions, rows


def put(directory: Path, question: str, pipeline: str, answer: str, mtime: float) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{abs(hash((question, pipeline, answer)))}.json"
    body = response(answer, pipeline=pipeline).model_dump(mode="json")
    path.write_text(
        json.dumps({"key": {"question": question, "pipeline": pipeline}, "response": body})
    )
    os.utime(path, (mtime, mtime))


def test_the_newest_answer_per_question_and_pipeline_wins(tmp_path: Path) -> None:
    put(tmp_path, "Q1?", "vector", "old", 100)
    put(tmp_path, "Q1?", "vector", "new", 200)

    found = cached_responses(tmp_path)

    assert found["Q1?"]["vector"].answer == "new"


def test_only_questions_with_all_three_pipelines_are_exported_in_set_order(
    tmp_path: Path,
) -> None:
    for question in ("B?", "A?", "C?"):
        for name in ("vector", "graph", "agent"):
            put(tmp_path, question, name, f"{question} {name}", 100)
    put(tmp_path, "Vector only?", "vector", "x", 100)

    queries = sample_queries(cached_responses(tmp_path), order=["C?", "A?"])

    assert [q.question for q in queries.questions] == ["C?", "A?", "B?"]
    assert list(queries.questions[0].responses) == ["vector", "graph", "agent"]


def test_main_writes_queries_and_evaluations_or_fails_when_nothing_is_complete(
    tmp_path: Path,
) -> None:
    cache, out = tmp_path / "cache", tmp_path / "out"
    put(cache / "answers", "Only vector?", "vector", "x", 100)

    results = tmp_path / "results"
    write_report(results / "pilot", rows(), SETTINGS, decisions(), COVERAGE)
    args = ["--cache", str(cache), "--results", str(results), "--out", str(out), "--ids", "all"]

    assert main(args) == 1
    for name in ("graph", "agent"):
        put(cache / "answers", "Only vector?", name, "y", 100)
    assert main(args) == 0

    written = json.loads((out / "queries.json").read_text())
    assert written["questions"][0]["question"] == "Only vector?"
    assert [run["name"] for run in json.loads((out / "evaluations.json").read_text())] == ["pilot"]
    run = json.loads((out / "evaluations" / "pilot.json").read_text())
    assert run["summary"]["settings"]["date"] == SETTINGS.date
    assert len(run["per_question"]) == 6


def test_only_the_chosen_questions_are_exported_without_source_text(tmp_path: Path) -> None:
    for question in ("A?", "B?"):
        for name in ("vector", "graph", "agent"):
            put(tmp_path, question, name, f"{question} {name}", 100)

    queries = sample_queries(cached_responses(tmp_path), order=[], only={"B?"})

    assert [q.question for q in queries.questions] == ["B?"]
    sources = queries.questions[0].responses["vector"].sources
    assert sources and all(source.text == "" for source in sources)
    assert [source.pmid for source in sources] == ["111", "222", "333"]


def test_only_the_newest_run_is_exported_and_stale_runs_are_removed(tmp_path: Path) -> None:
    results, out = tmp_path / "results", tmp_path / "out"
    write_report(results / "older", rows(), SETTINGS, decisions(), COVERAGE)
    newer = SETTINGS.model_copy(update={"date": "2026-12-28"})
    write_report(results / "newer", rows(), newer, decisions(), COVERAGE)
    stale = out / "evaluations" / "gone.json"
    stale.parent.mkdir(parents=True)
    stale.write_text("{}")

    runs = export_evaluations(results, out)

    assert [run.name for run in runs] == ["newer"]
    assert sorted(path.name for path in (out / "evaluations").iterdir()) == ["newer.json"]
