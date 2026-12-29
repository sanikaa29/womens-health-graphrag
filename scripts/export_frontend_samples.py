import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path

from pydantic import BaseModel, TypeAdapter

from backend.config import PROJECT_ROOT
from backend.evaluation.cache import CACHE_DIR
from backend.evaluation.dataset import EVAL_QUESTIONS, load_eval_questions
from backend.evaluation.results import RESULTS_DIR, RunInfo, list_runs, load_run
from backend.pipelines.schemas import QueryResponse

SAMPLE_DIR = PROJECT_ROOT / "frontend" / "public" / "sample"
PIPELINES = ("vector", "graph", "agent")
# The committed snapshot: one question per route and question type, so sample mode works from a
# fresh clone. "all" exports every question with cached answers.
SAMPLE_IDS = ("q02", "q05", "q11", "q17", "q21", "q23", "q31", "q36")


class SampleQuery(BaseModel):
    question: str
    responses: dict[str, QueryResponse]


class SampleQueries(BaseModel):
    questions: list[SampleQuery]


def cached_responses(answers_dir: Path) -> dict[str, dict[str, QueryResponse]]:
    """The newest cached answer per question and pipeline."""
    found: dict[str, dict[str, tuple[float, QueryResponse]]] = {}
    for path in answers_dir.glob("*.json"):
        data = json.loads(path.read_text())
        key, response = data["key"], QueryResponse.model_validate(data["response"])
        modified = path.stat().st_mtime
        by_pipeline = found.setdefault(key["question"], {})
        current = by_pipeline.get(key["pipeline"])
        if current is None or modified > current[0]:
            by_pipeline[key["pipeline"]] = (modified, response)
    return {
        question: {name: response for name, (_, response) in by_pipeline.items()}
        for question, by_pipeline in found.items()
    }


def without_source_text(response: QueryResponse) -> QueryResponse:
    """The interface never shows chunk text, and the snapshot must not carry abstracts."""
    sources = [source.model_copy(update={"text": ""}) for source in response.sources]
    return response.model_copy(update={"sources": sources})


def sample_queries(
    responses: dict[str, dict[str, QueryResponse]],
    order: Sequence[str],
    only: set[str] | None = None,
) -> SampleQueries:
    """Only questions answered by all three pipelines, so every column has an answer; in the
    order of the evaluation set, then alphabetically. With only, just those questions."""
    rank = {question: index for index, question in enumerate(order)}
    complete = [
        q
        for q, by_pipeline in responses.items()
        if set(PIPELINES) <= set(by_pipeline) and (only is None or q in only)
    ]
    complete.sort(key=lambda q: (rank.get(q, len(rank)), q))
    return SampleQueries(
        questions=[
            SampleQuery(
                question=q,
                responses={name: without_source_text(responses[q][name]) for name in PIPELINES},
            )
            for q in complete
        ]
    )


def write_json(path: Path, model: BaseModel) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(model.model_dump_json(indent=1) + "\n")
    return path


def export_evaluations(results_dir: Path, out: Path) -> list[RunInfo]:
    """The newest run as the API serves it, so sample mode reads the same shapes. Files from
    earlier exports are removed."""
    runs = list_runs(results_dir)[:1]
    out.mkdir(parents=True, exist_ok=True)
    for stale in (out / "evaluations").glob("*.json"):
        stale.unlink()
    (out / "evaluations.json").write_bytes(TypeAdapter(list[RunInfo]).dump_json(runs, indent=1))
    for run in runs:
        write_json(out / "evaluations" / f"{run.name}.json", load_run(run.name, results_dir))
    return runs


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Export cached answers for the frontend.")
    parser.add_argument("--cache", type=Path, default=CACHE_DIR)
    parser.add_argument("--results", type=Path, default=RESULTS_DIR)
    parser.add_argument("--out", type=Path, default=SAMPLE_DIR)
    parser.add_argument(
        "--ids",
        default=",".join(SAMPLE_IDS),
        help='comma-separated evaluation question ids, or "all"',
    )
    args = parser.parse_args(argv)

    questions = load_eval_questions(EVAL_QUESTIONS)
    order = [q.question for q in questions]
    only = None
    if args.ids != "all":
        wanted = set(args.ids.split(","))
        only = {q.question for q in questions if q.id in wanted}
    queries = sample_queries(cached_responses(args.cache / "answers"), order, only)
    if not queries.questions:
        print("No question has cached answers from all three pipelines.", file=sys.stderr)
        return 1
    path = write_json(args.out / "queries.json", queries)
    print(f"Wrote {path} ({len(queries.questions)} questions)")
    runs = export_evaluations(args.results, args.out)
    print(f"Wrote {len(runs)} evaluation runs: {', '.join(run.name for run in runs) or 'none'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
