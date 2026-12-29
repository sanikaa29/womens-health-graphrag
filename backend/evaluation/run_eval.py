import argparse
import datetime as dt
import gc
import json
import logging
import os
import sys
import time
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any, Protocol

from pydantic import BaseModel

from backend.config import (
    AGENT_PATH,
    PROCESSED_DIR,
    QUESTION_MATCHING_PATH,
    Settings,
    feature_flags,
    get_settings,
)
from backend.evaluation.cache import AnswerKey, EvalCache, ScoreKey, file_hash, reference_digest
from backend.evaluation.dataset import (
    EVAL_QUESTIONS,
    ROUTER_HELDOUT,
    EvalQuestion,
    ReviewGateError,
    check_reviewed,
    load_eval_questions,
)
from backend.evaluation.judge import JudgeUnavailableError, PromptTooLongError
from backend.evaluation.report import (
    CoverageEvidence,
    EvalRow,
    RunSettings,
    write_report,
)
from backend.evaluation.results import RESULTS_DIR
from backend.evaluation.router_check import RouterDecision, load_router_questions
from backend.evaluation.scoring import METRICS_VERSION, AnswerScores, Scorer, failed_metrics
from backend.pipelines.graph_rag import SELECTION_VERSION
from backend.pipelines.schemas import QueryResponse

logger = logging.getLogger(__name__)

PIPELINES = ("vector", "graph", "agent")
DEFAULT_TOP_N = 8
GENERATION_FILE = "generation.json"


class GenerationRecord(BaseModel):
    """What the generation stage knew, so the scoring stage can find the cached answers and
    write the report without loading a pipeline, the re-ranker or the graph."""

    answer_llm: str
    prompt_versions: dict[str, str]
    retriever_models: dict[str, str | None]
    graph_fingerprint: str | None
    config_hashes: dict[str, str]
    min_score: float
    papers_extracted: int
    router: list[RouterDecision]

    def key(self, question: EvalQuestion, pipeline: str) -> AnswerKey:
        return answer_key(
            question,
            pipeline,
            llm=self.answer_llm,
            prompt_versions=self.prompt_versions,
            retriever_models=self.retriever_models,
            graph_fingerprint=self.graph_fingerprint,
            config_hashes=self.config_hashes,
        )


def save_generation(record: GenerationRecord, out: Path) -> Path:
    out.mkdir(parents=True, exist_ok=True)
    path = out / GENERATION_FILE
    path.write_text(record.model_dump_json(indent=1) + "\n", encoding="utf-8")
    return path


def load_generation(out: Path) -> GenerationRecord:
    path = out / GENERATION_FILE
    if not path.is_file():
        raise SystemExit(f"{path} not found: run with --only-generate and the same --out first")
    return GenerationRecord.model_validate_json(path.read_text(encoding="utf-8"))


class Answering(Protocol):
    def run(self, question: str, condition: str, top_n: int = ...) -> QueryResponse: ...


class Deciding(Protocol):
    def decide(self, question: str, condition: str) -> Mapping[str, Any]: ...


def pipeline_list(value: str) -> list[str]:
    names = [name.strip() for name in value.split(",") if name.strip()]
    unknown = [name for name in names if name not in PIPELINES]
    if not names or unknown:
        raise argparse.ArgumentTypeError(f"choose from {', '.join(PIPELINES)}")
    return list(dict.fromkeys(names))


def parse_args(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Answer the evaluation questions with each pipeline and score the answers."
    )
    parser.add_argument("--pipelines", type=pipeline_list, default=list(PIPELINES))
    parser.add_argument("--limit", type=int, help="first N questions only")
    parser.add_argument("--ids", help="comma-separated question ids")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--only-generate",
        action="store_true",
        help="stage A: answers and the router check (MedCPT, Pinecone, Neo4j, answer LLM)",
    )
    mode.add_argument(
        "--only-score",
        action="store_true",
        help="stage B: score cached answers with the local judge (no pipelines or graph)",
    )
    mode.add_argument(
        "--report-only",
        action="store_true",
        help="rewrite the report from cached scores, without the judge; fails if any is missing",
    )
    parser.add_argument(
        "--metrics-version",
        help="with --report-only: the metrics version the cached scores were made with",
    )
    parser.add_argument(
        "--citation-prompt-version",
        help="with --report-only: the citation judge prompt those scores used",
    )
    parser.add_argument("--date", help="with --report-only: the date the scores were made")
    parser.add_argument(
        "--rescore-failed",
        action="store_true",
        help="with --only-score: score again the cached metrics the judge failed on",
    )
    parser.add_argument(
        "--allow-unreviewed", action="store_true", help="run on unreviewed questions (pilot)"
    )
    parser.add_argument("--questions", type=Path, default=EVAL_QUESTIONS)
    parser.add_argument("--router-questions", type=Path, default=ROUTER_HELDOUT)
    parser.add_argument("--out", type=Path, help="results directory (default results/eval_DATE)")
    args = parser.parse_args(argv)
    if not args.report_only and (args.metrics_version or args.citation_prompt_version or args.date):
        parser.error("--metrics-version, --citation-prompt-version and --date need --report-only")
    if args.rescore_failed and not args.only_score:
        parser.error("--rescore-failed needs --only-score")
    return args


def select_questions(
    questions: list[EvalQuestion], limit: int | None, ids: str | None
) -> list[EvalQuestion]:
    if ids:
        wanted = [i.strip() for i in ids.split(",") if i.strip()]
        known = {q.id: q for q in questions}
        missing = [i for i in wanted if i not in known]
        if missing:
            raise ValueError(f"unknown question ids: {', '.join(missing)}")
        questions = [known[i] for i in wanted]
    return questions[:limit] if limit else questions


class AskedQuestion(Protocol):
    question: str
    condition: str


def answer_key(
    question: AskedQuestion,
    pipeline: str,
    *,
    llm: str,
    prompt_versions: dict[str, str],
    retriever_models: dict[str, str | None],
    graph_fingerprint: str | None,
    config_hashes: dict[str, str],
    top_n: int = DEFAULT_TOP_N,
) -> AnswerKey:
    # The vector pipeline does not read the graph or the agent rules.
    uses_graph = pipeline != "vector"
    return AnswerKey(
        question=question.question,
        condition=question.condition,
        top_n=top_n,
        pipeline=pipeline,
        llm=llm,
        prompt_versions=prompt_versions if uses_graph else {"answer": prompt_versions["answer"]},
        retriever_models=retriever_models,
        graph_fingerprint=graph_fingerprint if uses_graph else None,
        # Agent v2 flags such as hybrid retrieval change vector answers too.
        config_hashes=config_hashes
        if uses_graph
        else {k: v for k, v in config_hashes.items() if k == "features"},
    )


def generate(
    questions: Sequence[EvalQuestion],
    pipelines: Mapping[str, Answering],
    keys: Callable[[EvalQuestion, str], AnswerKey],
    cache: EvalCache,
) -> list[tuple[EvalQuestion, str, QueryResponse]]:
    answers = []
    for question in questions:
        for name, pipeline in pipelines.items():
            key = keys(question, name)
            response = cache.get_answer(key)
            if response is None:
                response = pipeline.run(question.question, question.condition, top_n=DEFAULT_TOP_N)
                cache.put_answer(key, response)
                logger.info(
                    "answered %s with %s in %.1f s",
                    question.id,
                    name,
                    response.timings.total_ms / 1000,
                )
            answers.append((question, name, response))
    return answers


def cached_answers(
    questions: Sequence[EvalQuestion],
    pipelines: Sequence[str],
    keys: Callable[[EvalQuestion, str], AnswerKey],
    cache: EvalCache,
) -> list[tuple[EvalQuestion, str, QueryResponse]]:
    answers = []
    for question in questions:
        for name in pipelines:
            response = cache.get_answer(keys(question, name))
            if response is None:
                logger.warning("no cached answer for %s on %s", question.id, name)
                continue
            answers.append((question, name, response))
    return answers


def score(
    answers: Sequence[tuple[EvalQuestion, str, QueryResponse]],
    scorer: Scorer,
    keys: Callable[[EvalQuestion, str], AnswerKey],
    cache: EvalCache,
    *,
    judge: str,
    embeddings: str,
    rescore_failed: bool = False,
) -> list[EvalRow]:
    """Scores each answer once; with rescore_failed, cached scores also get the Ragas metrics
    the judge failed on scored again."""
    rows = []
    for question, name, response in answers:
        key = ScoreKey(
            answer=keys(question, name).digest(),
            judge=judge,
            embeddings=embeddings,
            metrics_version=METRICS_VERSION,
            reference=reference_digest(question),
        )
        cached = cache.get_scores(key)
        if cached is None:
            try:
                scores = scorer.score(question, response)
            except (PromptTooLongError, JudgeUnavailableError) as error:
                raise SystemExit(f"stopped scoring {question.id} on {name}: {error}") from None
            cache.put_scores(key, scores.model_dump())
            logger.info(
                "scored %s on %s: %d judge calls in %.0f s",
                question.id,
                name,
                sum(scores.judge_calls.values()),
                scores.judge_seconds,
            )
        else:
            scores = AnswerScores.model_validate(cached)
            failed = failed_metrics(scores) if rescore_failed else []
            if failed:
                try:
                    scores = scorer.rescore(question, response, scores)
                except (PromptTooLongError, JudgeUnavailableError) as error:
                    raise SystemExit(
                        f"stopped rescoring {question.id} on {name}: {error}"
                    ) from None
                cache.put_scores(key, scores.model_dump())
                still = failed_metrics(scores)
                logger.info(
                    "rescored %s on %s: %s%s",
                    question.id,
                    name,
                    ", ".join(failed),
                    f"; still failing: {', '.join(still)}" if still else "",
                )
        rows.append(EvalRow(question=question, pipeline=name, response=response, scores=scores))
    return rows


def cached_rows(
    answers: Sequence[tuple[EvalQuestion, str, QueryResponse]],
    keys: Callable[[EvalQuestion, str], AnswerKey],
    cache: EvalCache,
    *,
    judge: str,
    embeddings: str,
    metrics_version: str,
) -> list[EvalRow]:
    """The rows of a report from cached scores alone; every answer must have one."""
    rows, missing = [], []
    for question, name, response in answers:
        key = ScoreKey(
            answer=keys(question, name).digest(),
            judge=judge,
            embeddings=embeddings,
            metrics_version=metrics_version,
            reference=reference_digest(question),
        )
        cached = cache.get_scores(key)
        if cached is None:
            missing.append(f"{question.id} on {name}")
            continue
        scores = AnswerScores.model_validate(cached)
        rows.append(EvalRow(question=question, pipeline=name, response=response, scores=scores))
    if missing:
        raise SystemExit(
            f"no cached scores for metrics version {metrics_version}: {', '.join(missing)}"
        )
    return rows


def judge_label(settings: Settings) -> str:
    return f"{settings.eval_judge_model} (Ollama, num_ctx {settings.eval_judge_num_ctx})"


def route_heldout(agent: Deciding, path: Path) -> list[RouterDecision]:
    decisions = []
    for question in load_router_questions(path):
        state = agent.decide(question.question, question.condition)
        decisions.append(
            RouterDecision(
                question=question,
                route=state["route"],
                reason=state["reasons"][-1],
                question_type=state.get("question_type"),
            )
        )
    return decisions


def coverage_evidence(
    answers: Sequence[tuple[EvalQuestion, str, QueryResponse]],
    count_mentions: Callable[[Sequence[str]], int],
    min_score: float,
) -> list[CoverageEvidence]:
    """For each unanswerable question: what retrieval found, and how many papers mention it."""
    evidence: dict[str, CoverageEvidence] = {}
    for question, _, response in answers:
        if question.answerable or question.id in evidence or question.coverage is None:
            continue
        scores = [c.rerank_score for c in response.sources if c.rerank_score is not None]
        evidence[question.id] = CoverageEvidence(
            question_id=question.id,
            question=question.question,
            retrieval_insufficient=response.insufficient_evidence
            or sum(not c.low_relevance for c in response.sources) < 2,
            passing_papers=sum(not c.low_relevance for c in response.sources),
            top_rerank_score=max(scores) if scores else None,
            min_score=min_score,
            terms=question.coverage.terms,
            papers_mentioning=count_mentions(question.coverage.terms),
        )
    return list(evidence.values())


def papers_extracted(directory: Path) -> int:
    from ingestion.s06_extract_claims import ClaimFiles

    latest = {run.pmid: run.status for run in ClaimFiles(directory).runs()}
    return sum(status == "ok" for status in latest.values())


def read_graph_fingerprint(settings: Settings, condition: str) -> str | None:
    from backend.graph.loader import READ_FINGERPRINT
    from backend.graph.queries import GraphUnavailableError, open_driver

    try:
        with open_driver(settings) as driver:
            records = driver.execute_query(READ_FINGERPRINT, condition=condition).records
    except GraphUnavailableError as error:
        logger.warning("graph fingerprint unavailable: %s", error)
        return None
    except Exception as error:  # the driver raises several unrelated types when Neo4j is down
        logger.warning("graph fingerprint unavailable: %s", error)
        return None
    return records[0]["value"] if records else None


def build_scorer(settings: Settings) -> tuple[Scorer, str, str]:
    from ragas.metrics.collections import (
        AnswerCorrectness,
        AnswerRelevancy,
        ContextPrecisionWithReference,
        ContextRecall,
        Faithfulness,
    )

    from backend.evaluation.judge import MedCPTEmbeddings, build_judge
    from backend.prompts.loader import load_prompt
    from backend.retrieval.retriever import build_query_encoder

    judge = build_judge(settings)
    # Only the relevancy and correctness metrics embed text, and only with the query encoder.
    encoder, embeddings_name = build_query_encoder(settings)
    embeddings = MedCPTEmbeddings(encoder, embeddings_name)
    metrics = {
        "faithfulness": Faithfulness(llm=judge),
        "context_precision": ContextPrecisionWithReference(llm=judge),
        "context_recall": ContextRecall(llm=judge),
        # At temperature 0 every generated question is the same, so one is enough.
        "response_relevancy": AnswerRelevancy(llm=judge, embeddings=embeddings, strictness=1),
        "answer_correctness": AnswerCorrectness(llm=judge, embeddings=embeddings),
    }
    prompt = load_prompt("judge_citation", settings.eval_citation_prompt_version)
    return (
        Scorer(judge, metrics, prompt, embeddings=embeddings),
        judge_label(settings),
        embeddings_name,
    )


def build_pipelines(settings: Settings, names: Sequence[str]) -> dict[str, Any]:
    from backend.pipelines.agent_rag import build_agent_pipeline
    from backend.pipelines.graph_rag import build_graph_pipeline
    from backend.pipelines.vector_rag import build_vector_pipeline

    vector = build_vector_pipeline(settings)
    built: dict[str, Any] = {"vector": vector}
    graph = build_graph_pipeline(settings, vector)
    built["graph"] = graph
    built["agent"] = build_agent_pipeline(settings, vector, graph)
    return {name: built[name] for name in names} | {"_agent": built["agent"]}


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    for noisy in ("httpx", "neo4j", "urllib3", "transformers", "pinecone"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
    started = time.perf_counter()
    try:
        questions = load_eval_questions(args.questions)
        check_reviewed(questions, args.allow_unreviewed)
        questions = select_questions(questions, args.limit, args.ids)
    except (ReviewGateError, ValueError) as error:
        raise SystemExit(str(error)) from None

    from langsmith import tracing_context

    settings = tracing_off(get_settings())
    out = args.out or RESULTS_DIR / f"eval_{dt.date.today().isoformat()}"
    cache = EvalCache()
    with tracing_context(enabled=False):
        if not (args.only_score or args.report_only):
            record = generation_stage(settings, questions, args, cache)
            path = save_generation(record, out)
            print(f"Answers and router check done in {time.perf_counter() - started:.0f} s")
            print(f"Wrote {path}")
            if args.only_generate:
                return 0
            # The pipelines are out of scope now; collect them before the judge's models load.
            gc.collect()
        scoring_stage(settings, questions, args, cache, out)
    return 0


def tracing_off(settings: Settings) -> Settings:
    """Evaluation never traces, so it cannot use up the trace allowance. LangChain also reads
    the environment directly, including in threads the tracing context does not reach."""
    os.environ["LANGSMITH_TRACING"] = "false"
    os.environ["LANGCHAIN_TRACING_V2"] = "false"
    os.environ.pop("LANGCHAIN_TRACING", None)
    return settings.model_copy(update={"langsmith_tracing": False})


def config_hashes(settings: Settings) -> dict[str, str]:
    """Rules and settings that change graph and agent answers. Agent v2 flags appear only when
    enabled, so runs with every flag off keep the keys of earlier runs."""
    hashes = {
        "agent": file_hash(AGENT_PATH),
        "question_matching": file_hash(QUESTION_MATCHING_PATH),
        "graph_selection": SELECTION_VERSION,
    }
    flags = feature_flags(settings)
    if flags:
        hashes["features"] = json.dumps(flags, sort_keys=True)
    return hashes


def generation_stage(
    settings: Settings,
    questions: Sequence[EvalQuestion],
    args: argparse.Namespace,
    cache: EvalCache,
) -> GenerationRecord:
    built = build_pipelines(settings, args.pipelines)
    agent = built.pop("_agent")
    vector = built.get("vector") or agent.vector
    retriever = vector.retriever
    record = GenerationRecord(
        answer_llm=vector.llm.model,
        prompt_versions={
            "answer": vector.prompt.version,
            "graph_answer": agent.graph.prompt.version if agent.graph else "none",
        },
        retriever_models=retriever.models.model_dump(),
        graph_fingerprint=read_graph_fingerprint(settings, "pcos"),
        config_hashes=config_hashes(settings),
        min_score=retriever.min_score,
        papers_extracted=papers_extracted(PROCESSED_DIR / "pcos"),
        router=[],
    )
    answers = generate(questions, built, record.key, cache)
    print(f"Answers: {len(answers)}")
    record.router = route_heldout(agent, args.router_questions)
    return record


def scoring_stage(
    settings: Settings,
    questions: Sequence[EvalQuestion],
    args: argparse.Namespace,
    cache: EvalCache,
    out: Path,
) -> None:
    import ragas

    from backend.retrieval.chunk_store import STORE_FILENAME, ChunkStore
    from backend.retrieval.retriever import query_encoder_name, query_encoder_revision

    record = load_generation(out)
    started = time.perf_counter()
    answers = cached_answers(questions, args.pipelines, record.key, cache)
    if args.report_only:
        judge_name = judge_label(settings)
        embeddings_name = query_encoder_name(
            settings, query_encoder_revision(settings, PROCESSED_DIR)
        )
        metrics_version = args.metrics_version or METRICS_VERSION
        citation_version = args.citation_prompt_version or settings.eval_citation_prompt_version
        rows = cached_rows(
            answers,
            record.key,
            cache,
            judge=judge_name,
            embeddings=embeddings_name,
            metrics_version=metrics_version,
        )
    else:
        scorer, judge_name, embeddings_name = build_scorer(settings)
        metrics_version = METRICS_VERSION
        citation_version = scorer.citation_prompt.version
        rows = score(
            answers,
            scorer,
            record.key,
            cache,
            judge=judge_name,
            embeddings=embeddings_name,
            rescore_failed=args.rescore_failed,
        )
    with ChunkStore(PROCESSED_DIR / "pcos" / STORE_FILENAME) as store:
        coverage = coverage_evidence(answers, store.count_papers_mentioning, record.min_score)
    run_settings = RunSettings(
        date=args.date or dt.date.today().isoformat(),
        pipelines=list(args.pipelines),
        questions=len(questions),
        unreviewed=sum(not q.reviewed for q in questions),
        answer_llm=record.answer_llm,
        judge=judge_name,
        embeddings=embeddings_name,
        prompt_versions=record.prompt_versions | {"judge_citation": citation_version},
        retriever_models=record.retriever_models,
        graph_fingerprint=record.graph_fingerprint,
        papers_extracted=record.papers_extracted,
        ragas_version=ragas.__version__,
        metrics_version=metrics_version,
    )
    for path in write_report(out, rows, run_settings, record.router, coverage):
        print(f"Wrote {path}")
    print(f"Scored in {time.perf_counter() - started:.0f} s")


if __name__ == "__main__":
    sys.exit(main())
