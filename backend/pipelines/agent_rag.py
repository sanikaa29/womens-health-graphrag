import operator
import re
import time
import uuid
from collections.abc import Callable, Mapping, Sequence
from typing import Annotated, Any, Literal, NamedTuple, TypedDict

from langgraph.graph import END, START, StateGraph

from backend.config import (
    AgentConfig,
    ClassifyRules,
    PlanRules,
    RouteRules,
    Settings,
    load_agent_config,
)
from backend.graph.queries import (
    FindingDetail,
    GraphUnavailableError,
    MatchedConcept,
    match_concepts,
)
from backend.pipelines.citations import verify_citations
from backend.pipelines.graph_rag import (
    MAX_BACKGROUND,
    GraphRAGPipeline,
    ScoredFinding,
    build_graph_prompt,
    finding_citation,
    finding_out,
    select_findings,
    strong_findings,
    subgraph,
)
from backend.pipelines.schemas import (
    Citation,
    HealthCheck,
    ModelNames,
    PipelineTimings,
    QueryResponse,
    TraceStep,
    Usage,
)
from backend.pipelines.vector_rag import (
    RETRIED_WARNING,
    GeneratedAnswer,
    VectorRAGPipeline,
    abstained,
    abstention_retry_prompt,
    build_prompt,
    citation_for,
    generate_answer,
    retry_note,
    strong_sources,
)
from backend.prompts.loader import Prompt
from backend.retrieval.retriever import (
    DEFAULT_TOP_N,
    RetrievalFilters,
    RetrievalResult,
    RetrievalTimings,
    RetrievedChunk,
)

QuestionType = Literal["fact", "comparison", "risk", "open"]
Route = Literal["vector", "graph", "abstain", "safety"]
NO_PROMPT = "none"
NO_TIMINGS = RetrievalTimings(
    encode_ms=0, vector_search_ms=0, chunk_lookup_ms=0, rerank_ms=0, total_ms=0
)


class AgentState(TypedDict, total=False):
    question: str
    condition: str
    top_n: int
    filters: RetrievalFilters | None
    question_type: QuestionType
    sub_questions: list[str]
    seed_chunks: list[RetrievedChunk]
    retrieval_insufficient: bool
    retrieval_timings: RetrievalTimings
    retrieval_ms: float
    matched_concepts: list[MatchedConcept]
    candidate_findings: list[ScoredFinding]
    finding_details: list[FindingDetail]
    graph_error: str | None
    graph_ms: float
    route: Route
    reasons: list[str]
    answer: str
    citations: list[Citation]
    generated: GeneratedAnswer
    generation_ms: float
    warnings: Annotated[list[str], operator.add]
    agent_trace: Annotated[list[TraceStep], operator.add]


def _compile(patterns: Sequence[str]) -> list[re.Pattern[str]]:
    return [re.compile(pattern, re.IGNORECASE) for pattern in patterns]


def personal_request(question: str, patterns: Sequence[re.Pattern[str]]) -> str | None:
    """The text that marks a question as being about the asker's own health, if any."""
    for pattern in patterns:
        match = pattern.search(question)
        if match:
            return match.group(0)
    return None


class Classifier:
    def __init__(self, rules: ClassifyRules) -> None:
        self._rules: list[tuple[QuestionType, list[re.Pattern[str]]]] = [
            ("comparison", _compile(rules.comparison)),
            ("risk", _compile(rules.risk)),
            ("fact", _compile(rules.fact)),
        ]

    def classify(self, question: str) -> tuple[QuestionType, str | None]:
        text = question.strip()
        for question_type, patterns in self._rules:
            for pattern in patterns:
                match = pattern.search(text)
                if match:
                    return question_type, match.group(0).strip()
        return "open", None


def _words(text: str) -> list[str]:
    return re.findall(r"[\w'-]+", text.lower())


def comparison_queries(question: str, rules: PlanRules, condition_label: str | None) -> list[str]:
    """One retrieval query per option of a comparison: "Letrozole versus clomiphene for
    ovulation induction in PCOS" becomes "letrozole ovulation induction pcos" and "clomiphene
    ovulation induction pcos". Returns no queries when the question does not split into two
    options."""
    text = question.strip().rstrip("?.! ")
    separator = None
    for pattern in rules.separators:
        separator = re.search(pattern, text, re.IGNORECASE)
        if separator:
            break
    if separator is None:
        return []
    left, right = text[: separator.start()], text[separator.end() :]
    drop = {word.lower() for word in rules.drop_words}
    markers = {word.lower() for word in rules.context_markers}
    endings = {word.lower() for word in rules.option_endings}

    # "Which works better for ovulation, letrozole or clomiphene": context before the comma.
    left_context: list[str] = []
    if "," in left:
        before, left = left.rsplit(",", 1)
        left_context = [w for w in _words(before) if w not in drop]
    first = [w for w in _words(left) if w not in drop]

    right_words = _words(right)
    option: list[str] = []
    rest: list[str] = []
    for position, word in enumerate(right_words):
        if word in markers or word in endings:
            rest = right_words[position:]
            break
        option.append(word)
    second = [w for w in option if w not in drop]
    context = left_context + [w for w in rest if w not in drop and w not in endings]
    if not first or not second:
        return []
    queries = []
    for words in (first, second):
        query = " ".join([*words, *context])
        if condition_label and condition_label.lower() not in query.split():
            query = f"{query} {condition_label.lower()}"
        queries.append(query)
    return queries


def _score(chunk: RetrievedChunk) -> float:
    return chunk.rerank_score if chunk.rerank_score is not None else chunk.vector_score


def merge_results(results: Sequence[RetrievalResult], top_n: int) -> list[RetrievedChunk]:
    """The best chunk per paper across all queries, best first, renumbered."""
    best: dict[str, RetrievedChunk] = {}
    for result in results:
        for chunk in result.chunks:
            kept = best.get(chunk.pmid)
            if kept is None or _score(chunk) > _score(kept):
                best[chunk.pmid] = chunk
    ranked = sorted(best.values(), key=lambda chunk: (-_score(chunk), chunk.pmid))[:top_n]
    return [chunk.model_copy(update={"rank": rank}) for rank, chunk in enumerate(ranked, start=1)]


def timing_breakdown(timings: RetrievalTimings) -> str:
    return (
        f"encode {timings.encode_ms:,.0f} ms, vector search {timings.vector_search_ms:,.0f} ms, "
        f"chunk lookup {timings.chunk_lookup_ms:,.0f} ms, re-rank {timings.rerank_ms:,.0f} ms"
    )


def sum_timings(results: Sequence[RetrievalResult]) -> RetrievalTimings:
    fields = RetrievalTimings.model_fields
    return RetrievalTimings(
        **{name: sum(getattr(r.timings, name) for r in results) for name in fields}
    )


def finding_label(finding: FindingDetail) -> str:
    label = f"{finding.subject.name} -> {finding.outcome.name}"
    if finding.comparator is not None:
        label += f" vs {finding.comparator.name}"
    return f"{label}: {finding.papers} paper{'s' if finding.papers != 1 else ''}, {finding.grade}"


class RouteDecision(NamedTuple):
    route: Route
    reason: str


def decide_route(
    *,
    question_type: QuestionType,
    insufficient: bool,
    matches: Sequence[MatchedConcept],
    selected: Sequence[ScoredFinding],
    details: Mapping[str, FindingDetail],
    graph_error: str | None,
    rules: RouteRules,
) -> RouteDecision:
    """A finding counts when at least two of its subject, outcome and comparator are concepts
    of the question, the condition included, and one of them is named in full and is not the
    condition: "bisphenol A -> Hyperandrogenism" does not answer a question about measuring
    hyperandrogenism. Graph when a counted finding compares the two options of a comparison,
    has enough papers, or is Conflicting; abstain when retrieval found too little and no
    finding counts; vector otherwise."""
    if graph_error is not None:
        if insufficient:
            return RouteDecision(
                "abstain", f"retrieval insufficient and graph unavailable: {graph_error}"
            )
        return RouteDecision("vector", f"graph unavailable, vector search only: {graph_error}")
    asked = {m.key for m in matches}
    named = {m.key for m in matches if not m.condition and not m.partial}
    counted: list[tuple[FindingDetail, ScoredFinding]] = []
    for scored in selected:
        detail = details.get(scored.candidate.finding_id)
        if detail is None:
            continue
        found = scored.candidate
        ends = {found.subject_key, found.outcome_key}
        if found.comparator_key:
            ends.add(found.comparator_key)
        if len(ends & asked) >= 2 and ends & named:
            counted.append((detail, scored))
    if not counted:
        if insufficient:
            return RouteDecision("abstain", "retrieval insufficient and no finding matched")
        concepts = ", ".join(m.name for m in matches) or "none"
        return RouteDecision(
            "vector", f"no finding links two concepts of the question (concepts: {concepts})"
        )
    if question_type == "comparison" and rules.comparison_to_graph:
        for detail, scored in counted:
            found = scored.candidate
            if found.comparator_key in named and found.subject_key in named:
                return RouteDecision(
                    "graph", f"comparison answered by finding {finding_label(detail)}"
                )
    # counted keeps the selection order, best relevance score first, so each reason names the
    # highest-ranked finding that meets its rule.
    for detail, _ in counted:
        if detail.papers >= rules.min_papers:
            return RouteDecision("graph", f"finding {finding_label(detail)}")
    if rules.conflicting_to_graph:
        for detail, _ in counted:
            if detail.grade == "Conflicting":
                return RouteDecision("graph", f"finding {finding_label(detail)}")
    top = counted[0][0]
    if insufficient:
        return RouteDecision(
            "graph", f"retrieval insufficient; only evidence is finding {finding_label(top)}"
        )
    return RouteDecision(
        "vector",
        f"best finding {finding_label(top)}: fewer than {rules.min_papers} papers "
        "and not Conflicting",
    )


class AgentRAGPipeline:
    """Rule-based steps around one answer generation: a safety check, question type, a plan of
    retrieval queries, vector retrieval, a graph lookup and a route to the vector or the graph
    answer. Only the final step calls the LLM."""

    def __init__(
        self,
        *,
        vector: VectorRAGPipeline,
        graph: GraphRAGPipeline | None,
        config: AgentConfig,
        graph_error: str | None = None,
        abstention_retry: Prompt | None = None,
        citation_verifier: bool = False,
        clock: Callable[[], float] = time.perf_counter,
    ) -> None:
        self.vector = vector
        self.abstention_retry = abstention_retry
        self.citation_verifier = citation_verifier
        self.graph = graph
        self._config = config
        self._graph_error = graph_error or "the graph pipeline is not set up"
        self._clock = clock
        self._safety = _compile(config.safety.patterns)
        self._classifier = Classifier(config.classify)
        self._full = self._build(with_answer=True)
        self._decide = self._build(with_answer=False)

    @property
    def models(self) -> ModelNames:
        return self.vector.models

    def warm_up(self) -> None:
        pass

    def close(self) -> None:
        pass

    def health(self, condition: str) -> list[HealthCheck]:
        return []

    def _step(
        self, name: str, work: Callable[[AgentState], tuple[dict[str, Any], str, str]]
    ) -> Callable[[AgentState], dict[str, Any]]:
        def node(state: AgentState) -> dict[str, Any]:
            started = self._clock()
            update, decision, reason = work(state)
            ms = round((self._clock() - started) * 1000, 1)
            update["agent_trace"] = [TraceStep(node=name, decision=decision, reason=reason, ms=ms)]
            return update

        return node

    def _build(self, *, with_answer: bool) -> Any:
        graph = StateGraph(AgentState)
        graph.add_node("safety", self._step("safety", self._safety_node))
        graph.add_node("classify", self._step("classify", self._classify_node))
        graph.add_node("plan", self._step("plan", self._plan_node))
        graph.add_node("retrieve", self._step("retrieve", self._retrieve_node))
        graph.add_node("graph_lookup", self._step("graph_lookup", self._graph_node))
        graph.add_node("route", self._step("route", self._route_node))
        graph.add_edge(START, "safety")
        graph.add_conditional_edges(
            "safety",
            lambda state: END if state.get("route") == "safety" else "classify",
            {END: END, "classify": "classify"},
        )
        graph.add_edge("classify", "plan")
        graph.add_edge("plan", "retrieve")
        graph.add_edge("retrieve", "graph_lookup")
        graph.add_edge("graph_lookup", "route")
        if with_answer:
            graph.add_node("synthesize", self._step("synthesize", self._synthesize_node))
            graph.add_edge("route", "synthesize")
            graph.add_edge("synthesize", END)
        else:
            graph.add_edge("route", END)
        return graph.compile()

    def _safety_node(self, state: AgentState) -> tuple[dict[str, Any], str, str]:
        found = personal_request(state["question"], self._safety)
        if found is None:
            return {}, "pass", "no personal medical request"
        reason = f'personal medical request: "{found}"'
        update = {"route": "safety", "reasons": [reason], "answer": self._config.safety.response}
        return update, "blocked", reason

    def _classify_node(self, state: AgentState) -> tuple[dict[str, Any], str, str]:
        question_type, matched = self._classifier.classify(state["question"])
        reason = f'matched "{matched}"' if matched else "no rule matched"
        return {"question_type": question_type}, question_type, reason

    def _plan_node(self, state: AgentState) -> tuple[dict[str, Any], str, str]:
        question = state["question"]
        if state["question_type"] == "comparison":
            label = self._config.plan.condition_labels.get(state["condition"])
            queries = comparison_queries(question, self._config.plan, label)
            if queries:
                return (
                    {"sub_questions": queries},
                    f"{len(queries)} queries",
                    "one query per option: " + "; ".join(queries),
                )
            return {"sub_questions": [question]}, "1 query", "comparison did not split into options"
        return {"sub_questions": [question]}, "1 query", "the question as asked"

    def _retrieve_node(self, state: AgentState) -> tuple[dict[str, Any], str, str]:
        started = self._clock()
        results = []
        with self.vector.model_lock:
            for query in state["sub_questions"]:
                results.append(
                    self.vector.retriever.retrieve(
                        query, state["condition"], top_n=state["top_n"], filters=state["filters"]
                    )
                )
        merged = merge_results(results, state["top_n"])
        insufficient = all(bool(r.insufficient_evidence) for r in results)
        passing = sum(not chunk.low_relevance for chunk in merged)
        timings = sum_timings(results)
        update = {
            "seed_chunks": merged,
            "retrieval_insufficient": insufficient,
            "retrieval_timings": timings,
            "retrieval_ms": (self._clock() - started) * 1000,
        }
        decision = "insufficient" if insufficient else "sufficient"
        queries = f"{len(results)} quer{'y' if len(results) == 1 else 'ies'}"
        reason = (
            f"{len(merged)} papers from {queries}, {passing} above threshold; "
            f"{timing_breakdown(timings)}"
        )
        retries = sum(r.pinecone_retries for r in results)
        if retries:
            reason += f"; {retries} Pinecone {'retry' if retries == 1 else 'retries'}"
        return update, decision, reason

    def _graph_node(self, state: AgentState) -> tuple[dict[str, Any], str, str]:
        started = self._clock()
        empty: dict[str, Any] = {
            "matched_concepts": [],
            "candidate_findings": [],
            "finding_details": [],
        }
        if self.graph is None:
            update = {**empty, "graph_error": self._graph_error, "graph_ms": 0.0}
            update["warnings"] = [
                f"Graph unavailable, answered from vector search: {self._graph_error}"
            ]
            return update, "unavailable", self._graph_error
        condition = state["condition"]
        insufficient = state["retrieval_insufficient"]
        try:
            matches = match_concepts(
                state["question"],
                self.graph.concepts(condition),
                self.graph.filler,
                self.graph.condition_keys.get(condition),
                self.graph.matching,
            )
            seeds = (
                []
                if insufficient
                else sorted({c.pmid for c in state["seed_chunks"] if not c.low_relevance})
            )
            candidates = self.graph.queries.candidates(condition, [m.key for m in matches], seeds)
            selected = select_findings(candidates, matches, use_seeds=not insufficient)
            details = self.graph.queries.details([s.candidate.finding_id for s in selected])
        except GraphUnavailableError as error:
            update = {
                **empty,
                "graph_error": str(error),
                "graph_ms": (self._clock() - started) * 1000,
            }
            update["warnings"] = [f"Graph unavailable, answered from vector search: {error}"]
            return update, "unavailable", str(error)
        update = {
            "matched_concepts": matches,
            "candidate_findings": selected,
            "finding_details": details,
            "graph_error": None,
            "graph_ms": (self._clock() - started) * 1000,
        }
        names = ", ".join(m.name for m in matches) or "none"
        return update, f"{len(details)} findings", f"concepts: {names}"

    def _route_node(self, state: AgentState) -> tuple[dict[str, Any], str, str]:
        decision = decide_route(
            question_type=state["question_type"],
            insufficient=state["retrieval_insufficient"],
            matches=state["matched_concepts"],
            selected=state["candidate_findings"],
            details={d.finding_id: d for d in state["finding_details"]},
            graph_error=state.get("graph_error"),
            rules=self._config.route,
        )
        return (
            {"route": decision.route, "reasons": [decision.reason]},
            decision.route,
            decision.reason,
        )

    def _synthesize_node(self, state: AgentState) -> tuple[dict[str, Any], str, str]:
        started = self._clock()
        route = state["route"]
        passing = [c for c in state["seed_chunks"] if not c.low_relevance]
        if route == "abstain":
            generated = abstained()
        elif route == "graph" and self.graph is not None:
            findings = state["finding_details"]
            background = passing[:MAX_BACKGROUND]
            sources = {chunk.pmid: citation_for(chunk) for chunk in background}
            for finding in findings:
                for paper in finding.evidence:
                    sources.setdefault(paper.pmid, finding_citation(paper))
            generated = generate_answer(
                self.vector.llm,
                self.graph.prompt.text,
                build_graph_prompt(state["question"], findings, background),
                sources,
                retry=retry_note(
                    self.abstention_retry,
                    lambda: (
                        strong_findings(findings, state.get("matched_concepts", []))
                        or strong_sources(passing, self.vector.retriever.min_score)
                    ),
                ),
            )
        else:
            generated = generate_answer(
                self.vector.llm,
                self.vector.prompt.text,
                build_prompt(state["question"], passing),
                {chunk.pmid: citation_for(chunk) for chunk in passing},
                retry=retry_note(
                    self.abstention_retry,
                    lambda: strong_sources(passing, self.vector.retriever.min_score),
                ),
            )
        update = {
            "generated": generated,
            "answer": generated.answer,
            "citations": generated.citations,
            "generation_ms": (self._clock() - started) * 1000,
        }
        if route == "abstain":
            return update, "abstained", "no LLM call"
        decision = "model abstained" if generated.insufficient else "answered"
        if RETRIED_WARNING in generated.warnings:
            decision += " after one retry"
        return update, decision, f"{route} answer with {len(generated.citations)} citations"

    def _initial(
        self, question: str, condition: str, top_n: int, filters: RetrievalFilters | None
    ) -> AgentState:
        return {
            "question": question.strip(),
            "condition": condition,
            "top_n": top_n,
            "filters": filters,
            "warnings": [],
            "agent_trace": [],
        }

    def decide(
        self,
        question: str,
        condition: str,
        top_n: int = DEFAULT_TOP_N,
        filters: RetrievalFilters | None = None,
    ) -> AgentState:
        """Runs every step up to the route, without the answer step and so without the LLM."""
        return self._decide.invoke(self._initial(question, condition, top_n, filters))

    def run(
        self,
        question: str,
        condition: str,
        top_n: int = DEFAULT_TOP_N,
        filters: RetrievalFilters | None = None,
        *,
        trace_id: str | None = None,
    ) -> QueryResponse:
        started = self._clock()
        state: AgentState = self._full.invoke(self._initial(question, condition, top_n, filters))
        finished = self._clock()
        route = state["route"]
        generated = state.get("generated")
        graph_route = route == "graph" and self.graph is not None
        if route == "safety":
            prompt_version = NO_PROMPT
        elif graph_route:
            prompt_version = self.graph.prompt.id  # type: ignore[union-attr]
        else:
            prompt_version = self.vector.prompt.id
        details = state.get("finding_details", []) if graph_route else []
        retrieval_ms = state.get("retrieval_ms", 0.0)
        graph_ms = state.get("graph_ms", 0.0)
        response = QueryResponse(
            trace_id=trace_id or uuid.uuid4().hex,
            pipeline="agent",
            question=state["question"],
            condition=condition,
            answer=state["answer"],
            citations=state.get("citations", []),
            sources=state.get("seed_chunks", []),
            insufficient_evidence=bool(generated.insufficient) if generated else False,
            warnings=[*state.get("warnings", []), *(generated.warnings if generated else [])],
            timings=PipelineTimings(
                retrieval_ms=retrieval_ms,
                graph_ms=graph_ms,
                generation_ms=state.get("generation_ms", 0.0),
                total_ms=(finished - started) * 1000,
                retrieval=state.get("retrieval_timings", NO_TIMINGS),
            ),
            usage=generated.usage if generated else Usage(),
            finish_reason=generated.finish_reason if generated else None,
            prompt_version=prompt_version,
            models=self.models,
            findings=[finding_out(d) for d in details] if graph_route else None,
            graph=subgraph(details) if graph_route else None,
            route=route,
            agent_trace=state["agent_trace"],
        )
        if self.citation_verifier:
            response.warnings.extend(verify_citations(response))
        return response


def build_agent_pipeline(
    settings: Settings,
    vector: VectorRAGPipeline,
    graph: GraphRAGPipeline | None,
    graph_error: str | None = None,
) -> AgentRAGPipeline:
    return AgentRAGPipeline(
        vector=vector,
        graph=graph,
        config=load_agent_config(),
        graph_error=graph_error,
        abstention_retry=abstention_retry_prompt(settings),
        citation_verifier=settings.citation_verifier == "warn",
    )
