import csv
import logging
import re
from pathlib import Path

from pydantic import BaseModel, ValidationError

from backend.config import PROJECT_ROOT
from backend.evaluation.report import EvalSummary

logger = logging.getLogger(__name__)

RESULTS_DIR = PROJECT_ROOT / "results"
SUMMARY_FILE = "summary.json"
PER_QUESTION_FILE = "per_question.csv"
# A run is a folder directly under results/; nothing else can be named.
RUN_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,99}")


class InvalidRunNameError(ValueError):
    pass


class RunNotFoundError(LookupError):
    pass


class RunUnreadableError(RuntimeError):
    pass


class RunInfo(BaseModel):
    name: str
    date: str
    questions: int
    pipelines: list[str]
    metrics_version: str


class EvaluationRun(BaseModel):
    name: str
    summary: EvalSummary
    per_question: list[dict[str, str]]


def run_dir(results_dir: Path, name: str) -> Path:
    if not RUN_NAME.fullmatch(name) or ".." in name:
        raise InvalidRunNameError(f"invalid run name {name!r}")
    path = results_dir / name
    if path.resolve().parent != results_dir.resolve():
        raise InvalidRunNameError(f"invalid run name {name!r}")
    return path


def read_summary(path: Path) -> EvalSummary:
    try:
        return EvalSummary.model_validate_json(path.read_text())
    except (ValidationError, ValueError) as error:
        raise RunUnreadableError(f"{path.parent.name}/{SUMMARY_FILE} cannot be read") from error


def list_runs(results_dir: Path = RESULTS_DIR) -> list[RunInfo]:
    """Runs with a summary.json, newest first. Runs written before summary.json existed, or in
    an older format, are left out."""
    runs = []
    if not results_dir.is_dir():
        return runs
    for path in results_dir.iterdir():
        summary_path = path / SUMMARY_FILE
        if not RUN_NAME.fullmatch(path.name) or not summary_path.is_file():
            continue
        try:
            settings = read_summary(summary_path).settings
        except RunUnreadableError as error:
            logger.warning("%s", error)
            continue
        runs.append(
            RunInfo(
                name=path.name,
                date=settings.date,
                questions=settings.questions,
                pipelines=settings.pipelines,
                metrics_version=settings.metrics_version,
            )
        )
    return sorted(runs, key=lambda run: (run.date, run.name), reverse=True)


def load_run(name: str, results_dir: Path = RESULTS_DIR) -> EvaluationRun:
    path = run_dir(results_dir, name)
    summary_path = path / SUMMARY_FILE
    if not summary_path.is_file():
        raise RunNotFoundError(f"no evaluation run named {name!r}")
    summary = read_summary(summary_path)
    per_question: list[dict[str, str]] = []
    csv_path = path / PER_QUESTION_FILE
    if csv_path.is_file():
        with csv_path.open(newline="") as handle:
            per_question = list(csv.DictReader(handle))
    return EvaluationRun(name=name, summary=summary, per_question=per_question)
