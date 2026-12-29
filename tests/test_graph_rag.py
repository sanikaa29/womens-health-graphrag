from collections.abc import Sequence
from typing import Any

import pytest

from backend.config import load_question_matching_config
from backend.graph.queries import (
    Candidate,
    ConceptLabel,
    ConceptName,
    EvidenceLink,
    FindingDetail,
    GraphUnavailableError,
    MatchRules,
    PaperEvidence,
    condition_concept_key,
    match_concepts,
)
from backend.pipelines.graph_rag import (
    GraphRAGPipeline,
    build_graph_prompt,
    finding_out,
    select_findings,
    subgraph,
)
from backend.pipelines.vector_rag import ABSTENTION_ANSWER, LLM_ABSTENTION
from backend.prompts.loader import Prompt
from tests.test_vector_rag import FakeLLM, FakeRetriever, chunk

FILLER = frozenset({"rate", "risk", "level", "the", "of", "in", "treatment"})
PCOS = condition_concept_key("D011085")
METFORMIN = "ent:Chemical:MESH:D008687"
INSULIN = "ent:Chemical:MESH:D007328"
IR = "ent:Disease:MESH:D007333"
HIRSUTISM = "ent:Disease:MESH:D006628"
OC = "txt:oral contraceptives"
MATCHING = MatchRules.from_config(load_question_matching_config())
CONCEPTS = [
    ConceptName(key=PCOS, name="Polycystic Ovary Syndrome", aliases=["PCOS"]),
    ConceptName(key=METFORMIN, name="Metformin", aliases=["metformin hydrochloride"]),
    ConceptName(key=INSULIN, name="Insulin"),
    ConceptName(key=IR, name="Insulin Resistance", aliases=["IR"]),
    ConceptName(key=HIRSUTISM, name="Hirsutism"),
    ConceptName(key=OC, name="Oral contraceptives", aliases=["OCP"]),
]
PROMPT = Prompt(name="answer_graph", version="v1", text="GRAPH RULES")
QUESTION = "Does metformin improve insulin resistance in PCOS?"


def candidate(
    finding_id: str,
    subject: str,
    outcome: str,
    *,
    comparator: str | None = None,
    papers: int = 1,
    seeds: Sequence[str] = (),
) -> Candidate:
    return Candidate(
        finding_id=finding_id,
        subject_key=subject,
        outcome_key=outcome,
        comparator_key=comparator,
        papers=papers,
        seed_pmids=list(seeds),
    )


def evidence(pmid: str, stance: int | str, study_type: str = "RCT", **fields: Any) -> PaperEvidence:
    values: dict[str, Any] = {
        "pmid": pmid,
        "title": f"Title {pmid}",
        "journal": f"Journal {pmid}",
        "year": 2020,
        "study_type": study_type,
        "stance": stance,
        "weight": 0.8,
        "claims": 1,
        "claim_id": f"{pmid}:c0",
        "quote": f"Exact sentence of {pmid}.",
        "sentence_id": f"{pmid}:s3",
        "effect_size": None,
        "significant": True,
    }
    values.update(fields)
    return PaperEvidence(**values)


def finding(
    finding_id: str,
    papers: Sequence[PaperEvidence],
    *,
    grade: str = "High",
    direction: int | None = 1,
    agreement: float = 1.0,
    claim_type: str = "treatment_effect",
    subject: tuple[str, str] = (METFORMIN, "Metformin"),
    outcome: tuple[str, str] = (IR, "Insulin Resistance"),
    comparator: tuple[str, str] | None = None,
    links: Sequence[EvidenceLink] = (),
) -> FindingDetail:
    return FindingDetail(
        finding_id=finding_id,
        claim_type=claim_type,
        subject=ConceptLabel(key=subject[0], name=subject[1]),
        outcome=ConceptLabel(key=outcome[0], name=outcome[1]),
        comparator=ConceptLabel(key=comparator[0], name=comparator[1]) if comparator else None,
        grade=grade,
        agreement=agreement,
        direction=direction,
        papers=len(papers),
        weight_positive=1.0,
        weight_null=0.0,
        weight_negative=0.0,
        weight_mixed=0.0,
        evidence=list(papers),
        links=list(links),
    )


MET_IR = finding(
    "pcos:tx:met>ir",
    [
        evidence("444", 1, "Meta-Analysis", effect_size="SMD -0.5"),
        evidence("555", 0, "Cohort"),
        evidence("666", "mixed"),
    ],
    grade="Conflicting",
    agreement=0.62,
    links=[
        EvidenceLink(
            relation="contradicts",
            kind="null_vs_effect",
            source_claim="444:c0",
            source_pmid="444",
            target_claim="555:c0",
            target_pmid="555",
        )
    ],
)


class FakeQueries:
    def __init__(
        self,
        candidates: Sequence[Candidate] = (),
        details: Sequence[FindingDetail] = (),
        concepts: Sequence[ConceptName] = CONCEPTS,
    ) -> None:
        self._candidates = list(candidates)
        self._details = {d.finding_id: d for d in details}
        self._concepts = list(concepts)
        self.error: Exception | None = None
        self.calls: list[tuple[str, Any]] = []
        self.closed = False
        self.findings = 2922

    def _fail(self) -> None:
        if self.error is not None:
            raise self.error

    def concept_names(self, condition: str) -> list[ConceptName]:
        self.calls.append(("concept_names", condition))
        self._fail()
        return self._concepts

    def candidates(
        self, condition: str, concept_keys: Sequence[str], seed_pmids: Sequence[str]
    ) -> list[Candidate]:
        self.calls.append(("candidates", (sorted(concept_keys), list(seed_pmids))))
        self._fail()
        return self._candidates

    def details(self, finding_ids: Sequence[str]) -> list[FindingDetail]:
        self.calls.append(("details", list(finding_ids)))
        self._fail()
        return [self._details[i] for i in finding_ids if i in self._details]

    def check(self, condition: str) -> int:
        self._fail()
        return self.findings

    def close(self) -> None:
        self.closed = True


def make_graph_pipeline(
    queries: FakeQueries,
    llm: FakeLLM,
    retriever: FakeRetriever | None = None,
) -> GraphRAGPipeline:
    return GraphRAGPipeline(
        retriever=retriever or FakeRetriever([chunk("111", 1), chunk("222", 2)]),
        queries=queries,
        llm=llm,
        prompt=PROMPT,
        filler=FILLER,
        condition_keys={"pcos": PCOS},
        matching=MATCHING,
    )


def keys(question: str) -> dict[str, tuple[bool, bool]]:
    return {
        m.key: (m.partial, m.condition) for m in match_concepts(question, CONCEPTS, FILLER, PCOS)
    }


def test_question_words_match_names_and_aliases() -> None:
    assert keys(QUESTION) == {
        PCOS: (False, True),
        METFORMIN: (False, False),
        INSULIN: (True, False),
        IR: (False, False),
    }
    assert keys("Is metformin as effective as OCP for hirsutism?") == {
        METFORMIN: (False, False),
        OC: (False, False),
        HIRSUTISM: (False, False),
    }


def matched_names(question: str, concepts: list[ConceptName]) -> set[str]:
    return {m.name for m in match_concepts(question, concepts, FILLER, PCOS, MATCHING)}


def test_names_made_of_generic_words_do_not_match() -> None:
    concepts = [
        *CONCEPTS,
        ConceptName(key="txt:effective rate", name="effective rate"),
        ConceptName(key="txt:ovulation rate", name="Ovulation rate"),
    ]

    names = matched_names("Is metformin as effective as OCP for ovulation rate?", concepts)

    assert "effective rate" not in names
    assert {"Metformin", "Oral contraceptives", "Ovulation rate"} <= names


def test_short_text_names_do_not_match_but_short_entity_names_do() -> None:
    concepts = [
        ConceptName(key="txt:to", name="TO"),
        ConceptName(key=IR, name="Insulin Resistance", aliases=["IR"]),
        ConceptName(key="txt:oc", name="OC"),
    ]

    assert matched_names("Is IR linked to OC use?", concepts) == {"Insulin Resistance"}


def test_names_made_of_stopwords_and_filler_do_not_match() -> None:
    concepts = [
        ConceptName(key="txt:values measured", name="Values measured"),
        ConceptName(key="txt:level of", name="level of"),
        ConceptName(key=HIRSUTISM, name="Hirsutism"),
    ]
    filler = FILLER | {"value"}

    matches = match_concepts(
        "Which hormones are measured to assess hirsutism, and at what level of change?",
        concepts,
        filler,
        PCOS,
        MATCHING,
    )

    assert [m.name for m in matches] == ["Hirsutism"]


def test_the_graph_pipeline_applies_the_matching_rules() -> None:
    queries = FakeQueries(concepts=[*CONCEPTS, ConceptName(key="txt:er", name="effective rate")])
    pipeline = make_graph_pipeline(queries, FakeLLM("No finding answers this [PMID:111]."))

    pipeline.run("Is metformin as effective as OCP for hirsutism?", "pcos")

    candidate_call = next(args for name, args in queries.calls if name == "candidates")
    assert "txt:er" not in candidate_call[0]


def test_matching_uses_the_normalization_rules() -> None:
    # Plurals become singular and filler words are dropped on both sides.
    assert set(keys("Do oral contraceptives lower the risk of hirsutism?")) == {OC, HIRSUTISM}
    assert keys("What causes migraine headaches?") == {}
    # Every content word of a name must appear: "oral" alone is not oral contraceptives.
    assert keys("Oral health in women") == {}


def test_findings_linking_two_matched_concepts_rank_first() -> None:
    matches = match_concepts(QUESTION, CONCEPTS, FILLER, PCOS)
    candidates = [
        candidate("pcos>ir", PCOS, IR, papers=8),
        candidate("met>ir", METFORMIN, IR, papers=2),
        candidate("met>insulin", METFORMIN, INSULIN, papers=1),
        candidate("met>other", METFORMIN, "txt:other", papers=12),
        candidate("pcos>pcos", PCOS, PCOS, papers=1),
    ]

    ranked = select_findings(candidates, matches)

    assert [s.candidate.finding_id for s in ranked] == [
        "met>ir",  # 1 + 1 + 0.40
        "pcos>ir",  # 0.5 + 1 + 0.79
        "met>insulin",  # 1 + 0.5 + 0.25
        "met>other",  # 1 + 0.93, links one concept
    ]
    assert [s.links_two for s in ranked] == [True, True, True, False]
    # A finding from a concept to itself counts the concept once, and falls under the minimum.
    assert "pcos>pcos" not in {s.candidate.finding_id for s in ranked}


def test_scores_are_explained_by_their_parts() -> None:
    matches = {m.key: m for m in match_concepts(QUESTION, CONCEPTS, FILLER, PCOS)}
    [met_ir, pcos_ir, seeded] = select_findings(
        [
            candidate("met>ir", METFORMIN, IR, papers=1),
            candidate("pcos>ir", PCOS, IR, papers=3),
            candidate("other", "txt:a", "txt:b", papers=1, seeds=["111", "222", "333"]),
        ],
        list(matches.values()),
    )
    assert met_ir.score == 2.25  # 1 + 1 + 0.25 * log2(2)
    assert pcos_ir.score == 2.0  # 0.5 for the condition + 1 + 0.25 * log2(4)
    assert seeded.score == 1.25  # seeds capped at 1.0 + 0.25
    assert not seeded.links_two


def test_a_matched_comparator_adds_a_share() -> None:
    question = "Is metformin as effective as oral contraceptives for hirsutism?"
    matches = match_concepts(question, CONCEPTS, FILLER, PCOS)
    [head_to_head, plain] = select_findings(
        [
            candidate("met>hirsutism", METFORMIN, HIRSUTISM),
            candidate("met>hirsutism|vs:oc", METFORMIN, HIRSUTISM, comparator=OC),
        ],
        matches,
    )
    assert head_to_head.candidate.finding_id == "met>hirsutism|vs:oc"
    assert head_to_head.score == plain.score + 0.5


def test_findings_comparing_a_subject_with_itself_are_left_out() -> None:
    matches = match_concepts(QUESTION, CONCEPTS, FILLER, PCOS)
    selected = select_findings(
        [
            candidate("met>ir|vs:met", METFORMIN, IR, comparator=METFORMIN, papers=4),
            candidate("met>ir|vs:oc", METFORMIN, IR, comparator=OC),
        ],
        matches,
    )

    assert [s.candidate.finding_id for s in selected] == ["met>ir|vs:oc"]


def test_findings_matching_only_the_condition_are_left_out() -> None:
    question = "What are the Rotterdam criteria for diagnosing PCOS?"
    matches = match_concepts(question, CONCEPTS, FILLER, PCOS)
    assert [m.key for m in matches] == [PCOS]

    selected = select_findings(
        [
            candidate("pcos>bmi", PCOS, "txt:bmi", papers=20, seeds=["111", "222"]),
            candidate("a>b", "txt:a", "txt:b", papers=1, seeds=["111", "222"]),
        ],
        matches,
    )

    # The PCOS -> BMI finding touches the question only through PCOS; a finding found through
    # the seed papers alone is kept, as before.
    assert [s.candidate.finding_id for s in selected] == ["a>b"]


def test_selection_keeps_five_and_ignores_seeds_when_asked() -> None:
    matches = match_concepts(QUESTION, CONCEPTS, FILLER, PCOS)
    many = [candidate(f"met>ir{i}", METFORMIN, IR) for i in range(8)]
    seeded = candidate("other", "txt:a", "txt:b", papers=3, seeds=["111", "222"])

    assert len(select_findings([*many, seeded], matches)) == 5
    assert select_findings([seeded], matches, use_seeds=False) == []
    assert [s.candidate.finding_id for s in select_findings([seeded], matches)] == ["other"]


def test_context_puts_findings_first_with_grades_and_exact_quotes() -> None:
    chunks = [chunk("111", 1), chunk("222", 2)]

    prompt = build_graph_prompt(QUESTION, [MET_IR], chunks)

    assert prompt.index("Question:") < prompt.index("Findings:")
    assert prompt.index("Findings:") < prompt.index("Background sources:")
    finding_part = prompt[prompt.index("Finding 1") : prompt.index("Background sources:")]
    assert "Subject: Metformin\nOutcome: Insulin Resistance\n" in finding_part
    assert "Grade: Conflicting\nAgreement: 0.62\nMain direction: improves" in finding_part
    assert "- PMID 444, Meta-Analysis, 2020\n  Found: improves\n  Effect size: SMD -0.5" in (
        finding_part
    )
    assert '  Quote: "Exact sentence of 555."\n  Cite as: [PMID:555]' in finding_part
    assert "Found: no difference" in finding_part
    assert "Found: mixed results" in finding_part
    assert "Cite as: [PMID:111]" in prompt[prompt.index("Background sources:") :]


def test_association_stances_read_as_risks() -> None:
    association = finding(
        "pcos:as:cvd|pcos",
        [evidence("777", 1, "Cohort")],
        claim_type="association",
        comparator=None,
    )
    prompt = build_graph_prompt("Does PCOS raise cardiovascular risk?", [association], [])

    assert "Type: association" in prompt
    assert "Main direction: increased risk" in prompt
    assert "Background sources: none." in prompt


def test_findings_split_papers_by_stance() -> None:
    out = finding_out(MET_IR)

    assert [p.pmid for p in out.supporting] == ["444"]
    assert [p.pmid for p in out.contradicting] == ["555"]
    assert [p.pmid for p in out.mixed] == ["666"]
    assert out.grade == "Conflicting"
    assert out.direction == 1
    null_finding = finding(
        "f", [evidence("1", 0), evidence("2", 1), evidence("3", -1)], direction=0
    )
    split = finding_out(null_finding)
    assert [p.pmid for p in split.supporting] == ["1"]
    assert [p.pmid for p in split.contradicting] == ["2", "3"]


def test_subgraph_holds_findings_concepts_papers_and_links() -> None:
    graph = subgraph([MET_IR])

    kinds = {node.id: node.kind for node in graph.nodes}
    assert kinds == {
        "pcos:tx:met>ir": "finding",
        METFORMIN: "concept",
        IR: "concept",
        "pmid:444": "paper",
        "pmid:555": "paper",
        "pmid:666": "paper",
    }
    edges = {(e.source, e.target, e.kind, e.stance) for e in graph.edges}
    assert ("pcos:tx:met>ir", METFORMIN, "subject", None) in edges
    assert ("pmid:666", "pcos:tx:met>ir", "stance", "mixed") in edges
    assert ("pmid:444", "pmid:555", "contradicts", None) in edges


GRAPH_ANSWER = (
    "The evidence graph grades this finding Conflicting: a meta-analysis found metformin "
    "lowered insulin resistance [PMID:444], while a cohort study found no difference [PMID:555]."
)


def test_run_answers_from_findings_and_passes_grades_through() -> None:
    queries = FakeQueries(
        [candidate("pcos:tx:met>ir", METFORMIN, IR, papers=3, seeds=["111"])], [MET_IR]
    )
    llm = FakeLLM(GRAPH_ANSWER)
    pipeline = make_graph_pipeline(queries, llm)

    response = pipeline.run(QUESTION, "pcos")

    assert response.pipeline == "graph"
    assert response.answer == GRAPH_ANSWER
    assert [c.pmid for c in response.citations] == ["444", "555"]
    assert response.citations[0].title == "Title 444"
    assert response.citations[0].study_type == "Meta-Analysis"
    assert response.findings is not None and response.graph is not None
    assert [f.grade for f in response.findings] == ["Conflicting"]
    assert response.findings[0].agreement == 0.62
    assert response.timings.graph_ms is not None
    assert response.prompt_version == "answer_graph_v1"
    assert response.usage.input_tokens == 2000
    system, prompt = llm.calls[0]
    assert system == "GRAPH RULES"
    assert "Grade: Conflicting" in prompt
    concept_keys, seeds = queries.calls[1][1]
    assert concept_keys == sorted([PCOS, METFORMIN, INSULIN, IR])
    assert seeds == ["111", "222"]
    assert queries.calls[2] == ("details", ["pcos:tx:met>ir"])


def test_citations_outside_findings_and_background_are_removed() -> None:
    queries = FakeQueries([candidate("pcos:tx:met>ir", METFORMIN, IR)], [MET_IR])
    llm = FakeLLM("Metformin helped in one trial [PMID:999][PMID:111].")

    response = make_graph_pipeline(queries, llm).run(QUESTION, "pcos")

    assert response.answer == "Metformin helped in one trial [PMID:111]."
    assert any("PMID 999" in warning for warning in response.warnings)


@pytest.mark.parametrize(
    ("insufficient", "matched", "calls_llm"),
    [(True, False, False), (True, True, True), (False, False, True), (False, True, True)],
)
def test_abstains_only_when_retrieval_and_the_graph_both_come_up_empty(
    insufficient: bool, matched: bool, calls_llm: bool
) -> None:
    candidates = [candidate("pcos:tx:met>ir", METFORMIN, IR)] if matched else []
    queries = FakeQueries(candidates, [MET_IR])
    llm = FakeLLM(GRAPH_ANSWER)
    retriever = FakeRetriever([chunk("111", 1, low=insufficient)], insufficient=insufficient)

    response = make_graph_pipeline(queries, llm, retriever).run(QUESTION, "pcos")

    assert bool(llm.calls) == calls_llm
    if not calls_llm:
        assert response.answer == ABSTENTION_ANSWER
        assert response.insufficient_evidence
        assert response.findings == []
        assert response.usage.input_tokens == 0


def test_seeds_are_dropped_when_retrieval_is_insufficient() -> None:
    queries = FakeQueries([candidate("other", "txt:a", "txt:b", papers=3, seeds=["111", "222"])])
    llm = FakeLLM(GRAPH_ANSWER)
    retriever = FakeRetriever([chunk("111", 1, low=True)], insufficient=True)

    response = make_graph_pipeline(queries, llm, retriever).run("What causes migraine?", "pcos")

    assert queries.calls[1][1] == ([], [])
    assert response.answer == ABSTENTION_ANSWER
    assert llm.calls == []


def test_the_model_can_abstain() -> None:
    queries = FakeQueries([candidate("pcos:tx:met>ir", METFORMIN, IR)], [MET_IR])
    response = make_graph_pipeline(queries, FakeLLM(LLM_ABSTENTION)).run(QUESTION, "pcos")

    assert response.answer == LLM_ABSTENTION
    assert response.insufficient_evidence
    assert response.citations == []


def test_background_is_limited_to_five_chunks() -> None:
    chunks = [chunk(str(n), n) for n in range(1, 9)]
    llm = FakeLLM(GRAPH_ANSWER)

    make_graph_pipeline(FakeQueries(), llm, FakeRetriever(chunks)).run(QUESTION, "pcos")

    prompt = llm.calls[0][1]
    assert "Source 5" in prompt and "Source 6" not in prompt
    assert "Findings: none matched this question." in prompt


def test_concepts_load_once_and_retry_after_a_failure() -> None:
    queries = FakeQueries()
    queries.error = GraphUnavailableError("Neo4j is unavailable")
    pipeline = make_graph_pipeline(queries, FakeLLM(GRAPH_ANSWER))

    pipeline.warm_up()
    with pytest.raises(GraphUnavailableError):
        pipeline.run(QUESTION, "pcos")
    queries.error = None
    pipeline.run(QUESTION, "pcos")
    pipeline.run(QUESTION, "pcos")

    loads = [call for call in queries.calls if call[0] == "concept_names"]
    assert len(loads) == 3


def test_health_reports_neo4j() -> None:
    queries = FakeQueries()
    pipeline = make_graph_pipeline(queries, FakeLLM(GRAPH_ANSWER))

    [check] = pipeline.health("pcos")
    assert (check.name, check.ok, check.detail) == ("neo4j", True, "2,922 findings")

    queries.findings = 0
    assert not pipeline.health("pcos")[0].ok
    queries.error = GraphUnavailableError("Neo4j is unavailable: refused")
    [down] = pipeline.health("pcos")
    assert not down.ok
    assert "refused" in down.detail
