import argparse
import logging
import sys
import textwrap
from collections.abc import Sequence
from typing import Protocol

from backend.config import Settings, get_settings
from backend.graph.queries import GraphUnavailableError
from backend.llm import LLMError
from backend.pipelines.agent_rag import build_agent_pipeline
from backend.pipelines.graph_rag import build_graph_pipeline
from backend.pipelines.schemas import FindingOut, FindingPaper, QueryResponse
from backend.pipelines.vector_rag import build_vector_pipeline
from backend.retrieval.encoders import ModelNotCachedError
from backend.retrieval.retriever import DEFAULT_TOP_N, RetrieverError
from backend.retrieval.vector_index import VectorIndexError

WIDTH = 100
PROJECT_LOGGERS = ("backend", "scripts")
TITLES = {"vector": "Vector RAG", "graph": "GraphRAG", "agent": "Agent RAG"}
PIPELINES = ("vector", "graph", "agent")
STANCE_SIGNS = {1: "+1", 0: "0", -1: "-1", "mixed": "mixed"}
ERRORS = (
    RetrieverError,
    ModelNotCachedError,
    VectorIndexError,
    LLMError,
    GraphUnavailableError,
    ValueError,
)


class Answering(Protocol):
    def run(self, question: str, condition: str, top_n: int = DEFAULT_TOP_N) -> QueryResponse: ...

    def close(self) -> None: ...


def parse_args(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Answer one question with several pipelines, side by side."
    )
    parser.add_argument("question")
    parser.add_argument("--condition", default="pcos", help="key in config/conditions.yaml")
    parser.add_argument("--top", type=int, default=DEFAULT_TOP_N, help="sources to retrieve")
    parser.add_argument(
        "--pipelines",
        type=pipeline_list,
        default=list(PIPELINES),
        help="comma-separated, from vector, graph and agent (default: all three)",
    )
    return parser.parse_args(argv)


def pipeline_list(value: str) -> list[str]:
    names = [name.strip() for name in value.split(",") if name.strip()]
    unknown = [name for name in names if name not in PIPELINES]
    if not names or unknown:
        raise argparse.ArgumentTypeError(f"choose from {', '.join(PIPELINES)}; got {value!r}")
    return list(dict.fromkeys(names))


def make_pipelines(settings: Settings, names: Sequence[str]) -> dict[str, Answering]:
    """The graph and agent pipelines share the vector pipeline's models and client."""
    vector = build_vector_pipeline(settings)
    built: dict[str, Answering] = {"vector": vector}
    if "graph" in names or "agent" in names:
        graph = build_graph_pipeline(settings, vector)
        built["graph"] = graph
        if "agent" in names:
            built["agent"] = build_agent_pipeline(settings, vector, graph)
    return built


def _paper(paper: FindingPaper) -> str:
    quote = textwrap.shorten(paper.quote or "", WIDTH - 10, placeholder="...")
    return (
        f"      {STANCE_SIGNS[paper.stance]:>5}  PMID {paper.pmid}  {paper.study_type}  "
        f'{paper.year or "-"}: "{quote}"'
    )


def format_findings(findings: Sequence[FindingOut]) -> list[str]:
    lines = ["", "Findings:" if findings else "Findings: none"]
    for number, finding in enumerate(findings, start=1):
        versus = f" vs {finding.comparator}" if finding.comparator else ""
        direction = "-" if finding.direction is None else STANCE_SIGNS[finding.direction]
        lines.append(
            f"  {number}. {finding.subject} -> {finding.outcome}{versus} ({finding.claim_type})"
        )
        lines.append(
            f"     grade {finding.grade}, agreement {finding.agreement:.2f}, "
            f"direction {direction}; {len(finding.supporting)} supporting, "
            f"{len(finding.contradicting)} contradicting, {len(finding.mixed)} mixed"
        )
        for group in (finding.supporting, finding.contradicting, finding.mixed):
            lines.extend(_paper(paper) for paper in group)
    return lines


def format_section(response: QueryResponse) -> str:
    lines = [f"== {TITLES[response.pipeline]} ==", ""]
    for paragraph in response.answer.split("\n"):
        lines.extend(textwrap.wrap(paragraph, WIDTH) or [""])
    if response.insufficient_evidence:
        lines += ["", "Insufficient evidence: the answer abstains."]
    lines += ["", "Citations:" if response.citations else "Citations: none"]
    lines += [
        f"  PMID {c.pmid}  {c.year or '-'}  {c.study_type}  {c.title}" for c in response.citations
    ]
    if response.route is not None:
        lines += ["", f"Route: {response.route}", "Trace:"]
        lines += [
            f"  {step.node:<12} {step.decision:<16} {step.ms:>7.0f} ms  {step.reason}"
            for step in response.agent_trace or []
        ]
    if response.findings is not None:
        lines += format_findings(response.findings)
    lines += ["", "Warnings:" if response.warnings else "Warnings: none"]
    lines += [f"  - {warning}" for warning in response.warnings]
    t, u = response.timings, response.usage
    graph = f", graph {t.graph_ms:.0f} ms" if t.graph_ms is not None else ""
    lines += [
        "",
        f"Timings: retrieval {t.retrieval_ms:.0f} ms{graph}, generation "
        f"{t.generation_ms:.0f} ms, total {t.total_ms:.0f} ms",
        f"Tokens: {u.input_tokens:,} input, {u.output_tokens:,} output; "
        f"finish reason {response.finish_reason or '-'}; prompt {response.prompt_version}",
    ]
    return "\n".join(lines)


def format_comparison(question: str, responses: Sequence[QueryResponse]) -> str:
    sections = [f"Q: {question}", *(format_section(r) for r in responses)]
    return "\n\n".join(sections)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(message)s")
    for name in PROJECT_LOGGERS:
        logging.getLogger(name).setLevel(logging.INFO)
    try:
        pipelines = make_pipelines(get_settings(), args.pipelines)
        try:
            responses = [
                pipelines[name].run(args.question, args.condition, top_n=args.top)
                for name in args.pipelines
            ]
        finally:
            for pipeline in reversed(pipelines.values()):
                pipeline.close()
    except ERRORS as error:
        raise SystemExit(str(error)) from None
    print(format_comparison(args.question, responses))
    return 0


if __name__ == "__main__":
    sys.exit(main())
