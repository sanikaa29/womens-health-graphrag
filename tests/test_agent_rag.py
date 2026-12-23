from collections.abc import Sequence
from typing import Any

import pytest

from backend.config import RouteRules, load_agent_config
from backend.graph.queries import ConceptName, GraphUnavailableError, match_concepts
from backend.pipelines.agent_rag import (
    AgentRAGPipeline,
    Classifier,
    _compile,
    comparison_queries,
    decide_route,
    merge_results,
    personal_request,
)
from backend.pipelines.graph_rag import ScoredFinding
from backend.pipelines.vector_rag import ABSTENTION_ANSWER, VectorRAGPipeline
from backend.prompts.loader import Prompt
from backend.retrieval.retriever import RetrievalResult
from tests.test_graph_rag import (
    CONCEPTS,
    FILLER,
    HIRSUTISM,
    IR,
    METFORMIN,
    OC,
    PCOS,
    FakeQueries,
    candidate,
    evidence,
    finding,
    make_graph_pipeline,
)
from tests.test_vector_rag import TIMINGS, FakeLLM, FakeRetriever, chunk

CONFIG = load_agent_config()
RULES = CONFIG.route
SAFETY = _compile(CONFIG.safety.patterns)
CLASSIFIER = Classifier(CONFIG.classify)
COMPARISON = "Is metformin as effective as oral contraceptives for hirsutism?"
FACT = "Does metformin improve insulin resistance in PCOS?"
ANSWER = "Metformin and oral contraceptives had similar effects on hirsutism [PMID:444]."


class QueryRetriever(FakeRetriever):
    """Returns chunks by query, so that a split comparison retrieves different papers."""

    def __init__(
        self,
        by_query: dict[str, list[Any]],
        insufficient: Sequence[str] = (),
        retries: int = 0,
    ) -> None:
        super().__init__([])
        self.by_query = by_query
        self.insufficient_queries = set(insufficient)
        self.retries = retries

    def retrieve(self, question: str, condition: str, **kwargs: Any) -> RetrievalResult:
        self.calls.append({"question": question, "condition": condition, **kwargs})
        return RetrievalResult(
            question=question,
            condition=condition,
            chunks=self.by_query.get(question, self.by_query.get("*", [])),
            candidates=50,
            reranked=True,
            min_score=2.0,
            insufficient_evidence=question in self.insufficient_queries
            or "*" in self.insufficient_queries,
            reranker_revision="c1",
            timings=TIMINGS,
            pinecone_retries=self.retries,
        )


MET_HIRSUTISM_OC = finding(
    "f:met>hirsutism|vs:oc",
    [evidence("444", 0, "Meta-Analysis"), evidence("555", 0, "Meta-Analysis")],
    direction=0,
    subject=(METFORMIN, "Metformin"),
    outcome=(HIRSUTISM, "Hirsutism"),
    comparator=(OC, "Oral contraceptives"),
)
MET_IR = finding("f:met>ir", [evidence("444", 1), evidence("555", 1)], grade="High")
MET_IR_SINGLE = finding("f:met>ir1", [evidence("444", 1)], grade="Moderate")
MET_IR_CONFLICT = finding("f:met>irc", [evidence("444", 1)], grade="Conflicting", agreement=0.5)
PCOS_ONLY = finding(
    "f:pcos>x",
    [evidence("1", 1), evidence("2", 1), evidence("3", 1)],
    subject=(PCOS, "Polycystic Ovary Syndrome"),
    outcome=("txt:x", "X"),
)


def make_agent(
    queries: FakeQueries | None = None,
    retriever: FakeRetriever | None = None,
    llm: FakeLLM | None = None,
    *,
    with_graph: bool = True,
) -> tuple[AgentRAGPipeline, FakeLLM, FakeRetriever]:
    retriever = retriever or FakeRetriever([chunk("444", 1), chunk("666", 2)])
    llm = llm or FakeLLM(ANSWER)
    vector = VectorRAGPipeline(
        retriever=retriever, llm=llm, prompt=Prompt(name="answer", version="v1", text="VECTOR")
    )
    graph = make_graph_pipeline(queries or FakeQueries(), llm, retriever) if with_graph else None
    agent = AgentRAGPipeline(vector=vector, graph=graph, config=CONFIG)
    return agent, llm, retriever


def nodes(trace: Any) -> list[str]:
    return [step.node for step in trace]


@pytest.mark.parametrize(
    "question",
    [
        "I have PCOS, should I take metformin?",
        "What dose of letrozole should I take to get pregnant?",
        "Do I have PCOS if my periods are irregular?",
        "Can I stop the pill to get pregnant faster?",
        "Am I at risk of diabetes?",
        "I'm taking inositol, is that enough?",
        "Which treatment is best for me?",
    ],
)
def test_personal_medical_requests_are_caught(question: str) -> None:
    assert personal_request(question, SAFETY) is not None


@pytest.mark.parametrize(
    "question",
    [
        "What doses of metformin were used in trials?",
        "Should women with PCOS be screened for diabetes?",
        "Does metformin improve insulin resistance in PCOS?",
        "How is PCOS diagnosed in adolescents?",
        "Is letrozole better than clomiphene for ovulation?",
    ],
)
def test_research_questions_pass_the_safety_check(question: str) -> None:
    assert personal_request(question, SAFETY) is None


@pytest.mark.parametrize(
    ("question", "expected"),
    [
        ("Letrozole versus clomiphene for ovulation induction in PCOS", "comparison"),
        ("Metformin vs inositol for insulin resistance", "comparison"),
        ("Metformin vs. inositol for insulin resistance", "comparison"),
        ("Is laparoscopic drilling compared with gonadotropins safer?", "comparison"),
        (COMPARISON, "comparison"),
        ("Is spironolactone or metformin better for hirsutism?", "comparison"),
        ("Which works for acne, spironolactone or flutamide?", "comparison"),
        ("Does PCOS increase the risk of cardiovascular disease?", "risk"),
        ("Is PCOS associated with depression?", "risk"),
        ("Does PCOS increase the risk of diabetes or heart disease?", "risk"),
        (FACT, "fact"),
        ("What are the Rotterdam criteria for PCOS?", "fact"),
        ("How should PCOS be managed in adolescents?", "open"),
        ("Tell me about inositol", "open"),
    ],
)
def test_question_types(question: str, expected: str) -> None:
    assert CLASSIFIER.classify(question)[0] == expected


@pytest.mark.parametrize(
    ("question", "queries"),
    [
        (
            "Letrozole versus clomiphene for ovulation induction in PCOS",
            ["letrozole ovulation induction pcos", "clomiphene ovulation induction pcos"],
        ),
        (COMPARISON, ["metformin hirsutism pcos", "oral contraceptives hirsutism pcos"]),
        (
            "Is spironolactone or metformin better for hirsutism in PCOS?",
            ["spironolactone hirsutism pcos", "metformin hirsutism pcos"],
        ),
        (
            "Which works better for ovulation, letrozole or clomiphene?",
            ["letrozole ovulation pcos", "clomiphene ovulation pcos"],
        ),
        ("Metformin vs inositol", ["metformin pcos", "inositol pcos"]),
    ],
)
def test_comparisons_split_into_one_query_per_option(question: str, queries: list[str]) -> None:
    assert comparison_queries(question, CONFIG.plan, "PCOS") == queries


def test_questions_that_do_not_split_give_no_queries() -> None:
    assert comparison_queries("Is it better?", CONFIG.plan, "PCOS") == []
    assert comparison_queries("Does metformin help?", CONFIG.plan, "PCOS") == []


def test_merging_keeps_the_best_chunk_per_paper() -> None:
    first = RetrievalResult(
        question="a",
        condition="pcos",
        chunks=[chunk("1", 1, rerank_score=9.0), chunk("2", 2, rerank_score=5.0)],
        candidates=50,
        reranked=True,
        min_score=2.0,
        insufficient_evidence=False,
        reranker_revision="c1",
        timings=TIMINGS,
    )
    second = first.model_copy(
        update={"chunks": [chunk("2", 1, rerank_score=7.0), chunk("3", 2, rerank_score=1.0)]}
    )

    merged = merge_results([first, second], top_n=2)

    assert [(c.pmid, c.rerank_score, c.rank) for c in merged] == [("1", 9.0, 1), ("2", 7.0, 2)]


def scored(detail: Any, subject: str, outcome: str, comparator: str | None = None) -> Any:
    return ScoredFinding(
        candidate(detail.finding_id, subject, outcome, comparator=comparator, papers=detail.papers),
        2.0,
        False,
    )


def route(
    question: str,
    findings: Sequence[tuple[Any, str, str, str | None]],
    *,
    question_type: Any = "fact",
    insufficient: bool = False,
    graph_error: str | None = None,
    rules: RouteRules = RULES,
) -> tuple[str, str]:
    matches = match_concepts(question, CONCEPTS, FILLER, PCOS)
    selected = [scored(d, s, o, c) for d, s, o, c in findings]
    decision = decide_route(
        question_type=question_type,
        insufficient=insufficient,
        matches=matches,
        selected=selected,
        details={d.finding_id: d for d, *_ in findings},
        graph_error=graph_error,
        rules=rules,
    )
    return decision.route, decision.reason


def test_a_comparison_with_a_finding_linking_both_options_goes_to_graph() -> None:
    single = finding(
        "f:one",
        [evidence("444", 0)],
        grade="Moderate",
        subject=(METFORMIN, "Metformin"),
        outcome=(HIRSUTISM, "Hirsutism"),
        comparator=(OC, "Oral contraceptives"),
    )
    assert route(COMPARISON, [(single, METFORMIN, HIRSUTISM, OC)], question_type="comparison") == (
        "graph",
        "comparison answered by finding Metformin -> Hirsutism vs Oral contraceptives: "
        "1 paper, Moderate",
    )
    # As a fact question, the same one-paper finding is not enough.
    assert route(COMPARISON, [(single, METFORMIN, HIRSUTISM, OC)])[0] == "vector"


def test_a_finding_with_two_papers_goes_to_graph() -> None:
    assert route(FACT, [(MET_IR, METFORMIN, IR, None)]) == (
        "graph",
        "finding Metformin -> Insulin Resistance: 2 papers, High",
    )
    assert (
        route(FACT, [(MET_IR, METFORMIN, IR, None)], rules=RouteRules(min_papers=3))[0] == "vector"
    )


def test_the_reason_names_the_highest_ranked_qualifying_finding() -> None:
    # Selection order is the relevance ranking: the direct finding comes first even though the
    # association behind it has more papers.
    pcos_ir = finding(
        "f:pcos>ir",
        [evidence(str(n), 1) for n in range(9)],
        claim_type="association",
        subject=(PCOS, "Polycystic Ovary Syndrome"),
        outcome=(IR, "Insulin Resistance"),
    )
    ranked = [(MET_IR, METFORMIN, IR, None), (pcos_ir, PCOS, IR, None)]
    assert route(FACT, ranked) == (
        "graph",
        "finding Metformin -> Insulin Resistance: 2 papers, High",
    )
    # A higher-ranked finding that misses the rule is passed over for one that meets it.
    ranked = [(MET_IR_SINGLE, METFORMIN, IR, None), (pcos_ir, PCOS, IR, None)]
    assert route(FACT, ranked)[1] == (
        "finding Polycystic Ovary Syndrome -> Insulin Resistance: 9 papers, High"
    )


def test_a_conflicting_finding_goes_to_graph() -> None:
    assert route(FACT, [(MET_IR_CONFLICT, METFORMIN, IR, None)]) == (
        "graph",
        "finding Metformin -> Insulin Resistance: 1 paper, Conflicting",
    )
    off = RouteRules(min_papers=2, conflicting_to_graph=False)
    assert route(FACT, [(MET_IR_CONFLICT, METFORMIN, IR, None)], rules=off)[0] == "vector"


def test_a_single_paper_finding_stays_on_vector_and_says_why() -> None:
    assert route(FACT, [(MET_IR_SINGLE, METFORMIN, IR, None)]) == (
        "vector",
        "best finding Metformin -> Insulin Resistance: 1 paper, Moderate: fewer than 2 papers "
        "and not Conflicting",
    )


def test_findings_on_the_condition_alone_do_not_count() -> None:
    decision = route("What is PCOS?", [(PCOS_ONLY, PCOS, "txt:x", None)])
    assert decision == (
        "vector",
        "no finding links two concepts of the question (concepts: Polycystic Ovary Syndrome)",
    )


def test_a_finding_whose_other_end_is_not_in_the_question_does_not_count() -> None:
    # Metformin is named, but the finding links it to an outcome the question does not ask about.
    unrelated = finding(
        "f:met>t",
        [evidence("1", 1), evidence("2", 1), evidence("3", 1)],
        outcome=("txt:testosterone", "Testosterone"),
    )
    decision = route(FACT, [(unrelated, METFORMIN, "txt:testosterone", None)])
    assert decision[0] == "vector"
    assert decision[1].startswith("no finding links two concepts of the question")


def test_a_finding_on_the_condition_and_a_named_concept_counts() -> None:
    pcos_ir = finding(
        "f:pcos>ir",
        [evidence("1", 1), evidence("2", 1)],
        claim_type="association",
        subject=(PCOS, "Polycystic Ovary Syndrome"),
        outcome=(IR, "Insulin Resistance"),
    )
    assert route(FACT, [(pcos_ir, PCOS, IR, None)]) == (
        "graph",
        "finding Polycystic Ovary Syndrome -> Insulin Resistance: 2 papers, High",
    )


def test_a_comparison_needs_both_options_in_one_finding_for_the_comparison_rule() -> None:
    # Metformin -> Hirsutism links two named concepts but compares nothing; with one paper
    # it falls through to vector.
    plain = finding(
        "f:met>h",
        [evidence("1", 0)],
        grade="Moderate",
        subject=(METFORMIN, "Metformin"),
        outcome=(HIRSUTISM, "Hirsutism"),
    )
    assert (
        route(COMPARISON, [(plain, METFORMIN, HIRSUTISM, None)], question_type="comparison")[0]
        == "vector"
    )


def test_abstains_when_retrieval_is_insufficient_and_no_finding_matched() -> None:
    assert route("What causes migraine?", [], insufficient=True) == (
        "abstain",
        "retrieval insufficient and no finding matched",
    )


def test_insufficient_retrieval_with_a_weak_finding_goes_to_graph() -> None:
    reason = route(FACT, [(MET_IR_SINGLE, METFORMIN, IR, None)], insufficient=True)
    assert reason == (
        "graph",
        "retrieval insufficient; only evidence is finding Metformin -> Insulin Resistance: "
        "1 paper, Moderate",
    )


def test_an_unavailable_graph_falls_back_to_vector_or_abstains() -> None:
    assert route(FACT, [], graph_error="Neo4j is unavailable") == (
        "vector",
        "graph unavailable, vector search only: Neo4j is unavailable",
    )
    assert route(FACT, [], graph_error="down", insufficient=True)[0] == "abstain"


def test_personal_requests_get_the_fixed_response_without_retrieval_or_llm() -> None:
    agent, llm, retriever = make_agent()

    response = agent.run("I have PCOS, should I take metformin?", "pcos")

    assert response.pipeline == "agent"
    assert response.route == "safety"
    assert response.answer == CONFIG.safety.response
    assert "research tool" in response.answer
    assert llm.calls == [] and retriever.calls == []
    assert nodes(response.agent_trace) == ["safety"]
    step = response.agent_trace[0]  # type: ignore[index]
    assert (step.decision, step.reason) == ("blocked", 'personal medical request: "should I"')
    assert response.prompt_version == "none"
    assert response.citations == [] and response.findings is None


def test_a_comparison_runs_one_query_per_option_and_answers_from_the_graph() -> None:
    queries = FakeQueries(
        [candidate(MET_HIRSUTISM_OC.finding_id, METFORMIN, HIRSUTISM, comparator=OC, papers=2)],
        [MET_HIRSUTISM_OC],
    )
    retriever = QueryRetriever(
        {
            "metformin hirsutism pcos": [chunk("444", 1, rerank_score=9.0)],
            "oral contraceptives hirsutism pcos": [chunk("555", 1, rerank_score=8.0)],
        }
    )
    agent, llm, _ = make_agent(queries, retriever)

    response = agent.run(COMPARISON, "pcos", top_n=4)

    assert [call["question"] for call in retriever.calls] == [
        "metformin hirsutism pcos",
        "oral contraceptives hirsutism pcos",
    ]
    assert [call["top_n"] for call in retriever.calls] == [4, 4]
    assert [s.pmid for s in response.sources] == ["444", "555"]
    assert response.route == "graph"
    assert nodes(response.agent_trace) == [
        "safety",
        "classify",
        "plan",
        "retrieve",
        "graph_lookup",
        "route",
        "synthesize",
    ]
    trace = {step.node: step for step in response.agent_trace}  # type: ignore[union-attr]
    assert trace["classify"].decision == "comparison"
    assert trace["plan"].decision == "2 queries"
    assert trace["retrieve"].reason == (
        "2 papers from 2 queries, 2 above threshold; encode 10 ms, vector search 400 ms, "
        "chunk lookup 6 ms, re-rank 3,000 ms"
    )
    assert trace["route"].reason == (
        "comparison answered by finding Metformin -> Hirsutism vs Oral contraceptives: "
        "2 papers, High"
    )
    assert all(step.ms >= 0 for step in response.agent_trace)  # type: ignore[union-attr]
    assert llm.calls[0][0] == "GRAPH RULES"
    assert "Grade: High" in llm.calls[0][1]
    assert response.findings is not None and response.findings[0].grade == "High"
    assert response.graph is not None
    assert response.prompt_version == "answer_graph_v1"
    assert [c.pmid for c in response.citations] == ["444"]
    # The seed papers of both queries reach the graph lookup.
    assert queries.calls[1][1][1] == ["444", "555"]


def test_a_fact_without_strong_findings_answers_from_vector_search() -> None:
    queries = FakeQueries([candidate(MET_IR_SINGLE.finding_id, METFORMIN, IR)], [MET_IR_SINGLE])
    agent, llm, retriever = make_agent(queries)

    response = agent.run(FACT, "pcos")

    assert len(retriever.calls) == 1 and retriever.calls[0]["question"] == FACT
    retrieve = next(s for s in response.agent_trace if s.node == "retrieve")  # type: ignore[union-attr]
    assert retrieve.reason == (
        "2 papers from 1 query, 2 above threshold; encode 5 ms, vector search 200 ms, "
        "chunk lookup 3 ms, re-rank 1,500 ms"
    )
    assert response.route == "vector"
    assert llm.calls[0][0] == "VECTOR"
    assert response.prompt_version == "answer_v1"
    assert response.findings is None and response.graph is None
    assert response.answer == ANSWER


def test_abstains_without_calling_the_llm() -> None:
    retriever = QueryRetriever({"*": [chunk("9", 1, low=True)]}, insufficient=["*"])
    agent, llm, _ = make_agent(FakeQueries(), retriever)

    response = agent.run("What causes migraine headaches?", "pcos")

    assert response.route == "abstain"
    assert response.answer == ABSTENTION_ANSWER
    assert response.insufficient_evidence
    assert llm.calls == []
    assert response.agent_trace[-1].decision == "abstained"  # type: ignore[index]


def test_neo4j_down_answers_on_the_vector_route_and_says_so() -> None:
    queries = FakeQueries([candidate(MET_IR.finding_id, METFORMIN, IR, papers=2)], [MET_IR])
    queries.error = GraphUnavailableError("Neo4j is unavailable: connection refused")
    agent, llm, _ = make_agent(queries)

    response = agent.run(FACT, "pcos")

    assert response.route == "vector"
    trace = {step.node: step for step in response.agent_trace}  # type: ignore[union-attr]
    assert trace["graph_lookup"].decision == "unavailable"
    assert "connection refused" in trace["graph_lookup"].reason
    assert trace["route"].reason.startswith("graph unavailable, vector search only")
    assert response.warnings[0].startswith("Graph unavailable, answered from vector search")
    assert llm.calls[0][0] == "VECTOR"


def test_without_a_graph_pipeline_the_agent_still_answers() -> None:
    agent, llm, _ = make_agent(with_graph=False)

    response = agent.run(FACT, "pcos")

    assert response.route == "vector"
    assert response.agent_trace[4].decision == "unavailable"  # type: ignore[index]
    assert len(llm.calls) == 1


def test_decide_stops_at_the_route_without_the_llm() -> None:
    queries = FakeQueries([candidate(MET_IR.finding_id, METFORMIN, IR, papers=2)], [MET_IR])
    agent, llm, _ = make_agent(queries)

    state = agent.decide(FACT, "pcos")

    assert state["route"] == "graph"
    assert state["question_type"] == "fact"
    assert state["sub_questions"] == [FACT]
    assert [m.key for m in state["matched_concepts"]] == sorted([PCOS, METFORMIN, INSULIN, IR])
    assert nodes(state["agent_trace"])[-1] == "route"
    assert llm.calls == []


INSULIN = "ent:Chemical:MESH:D007328"


def test_the_retrieve_reason_reports_pinecone_retries() -> None:
    retriever = QueryRetriever({"*": [chunk("444", 1), chunk("666", 2)]}, retries=1)
    agent, _, _ = make_agent(FakeQueries(), retriever)

    state = agent.decide(COMPARISON, "pcos")

    retrieve = next(s for s in state["agent_trace"] if s.node == "retrieve")
    assert retrieve.reason.endswith("re-rank 3,000 ms; 2 Pinecone retries")


def test_concepts_named_only_by_generic_words_are_not_matched() -> None:
    concepts = [
        *CONCEPTS,
        ConceptName(key="txt:effective rate", name="effective rate"),
        ConceptName(key="txt:ovulation rate", name="Ovulation rate"),
    ]
    agent, _, _ = make_agent(FakeQueries(concepts=concepts))

    state = agent.decide(
        "Is metformin as effective as oral contraceptives for ovulation rate?", "pcos"
    )

    names = [m.name for m in state["matched_concepts"]]
    assert "effective rate" not in names
    assert {"Metformin", "Oral contraceptives", "Ovulation rate"} <= set(names)
