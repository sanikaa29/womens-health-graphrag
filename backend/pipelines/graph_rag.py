import logging
import math
import threading
import time
import uuid
from collections.abc import Callable, Mapping, Sequence
from contextlib import AbstractContextManager
from typing import NamedTuple

from backend.config import (
    QuestionMatchingConfig,
    Settings,
    load_conditions,
    load_normalization_config,
    load_question_matching_config,
)
from backend.graph.keys import entity_key
from backend.graph.queries import (
    Candidate,
    ConceptName,
    FindingDetail,
    GraphQueries,
    GraphUnavailableError,
    MatchedConcept,
    MatchRules,
    PaperEvidence,
    build_graph_queries,
    condition_concept_key,
    match_concepts,
    with_aliases,
)
from backend.pipelines.citations import verify_citations
from backend.pipelines.schemas import (
    PUBMED_URL,
    Citation,
    FindingOut,
    FindingPaper,
    GraphEdge,
    GraphNode,
    HealthCheck,
    ModelNames,
    PipelineTimings,
    QueryResponse,
    Subgraph,
)
from backend.pipelines.vector_rag import (
    Generator,
    Retrieval,
    VectorRAGPipeline,
    abstained,
    abstention_retry_prompt,
    citation_for,
    format_sources,
    generate_answer,
    retry_note,
    strong_sources,
)
from backend.prompts.loader import Prompt, load_prompt
from backend.retrieval.chunk_store import ChunkStore
from backend.retrieval.retriever import DEFAULT_TOP_N, RetrievalFilters, RetrievedChunk

logger = logging.getLogger(__name__)

# Raise when the rules that choose findings change, so cached graph answers are not reused.
SELECTION_VERSION = "2"
MAX_FINDINGS = 5
MAX_BACKGROUND = 5
MIN_SCORE = 1.0
FULL_MATCH = 1.0
# The condition's own concept is in nearly every finding, and a concept that is a strict part
# of a longer match ("insulin" in "insulin resistance") is a weaker sign of relevance.
WEAK_MATCH = 0.5
COMPARATOR_SHARE = 0.5
SEED_PAPER = 0.5
MAX_SEED = 1.0
PAPERS_FACTOR = 0.25

TREATMENT_STANCES: dict[int | str, str] = {
    1: "improves",
    0: "no difference",
    -1: "worsens",
    "mixed": "mixed results",
}
ASSOCIATION_STANCES: dict[int | str, str] = {
    1: "increased risk",
    0: "no association",
    -1: "decreased risk",
    "mixed": "mixed results",
}


class ScoredFinding(NamedTuple):
    candidate: Candidate
    score: float
    links_two: bool


def concept_weight(match: MatchedConcept) -> float:
    return WEAK_MATCH if match.partial or match.condition else FULL_MATCH


def score_candidate(
    candidate: Candidate, matches: Mapping[str, MatchedConcept], *, use_seeds: bool = True
) -> ScoredFinding:
    """Matched concepts count once each, so a finding from a concept to itself is no stronger
    than one match; a matched comparator adds a share; seed papers and the number of papers
    add a little."""
    ends = {candidate.subject_key, candidate.outcome_key}
    score = sum(concept_weight(matches[key]) for key in ends if key in matches)
    comparator = candidate.comparator_key
    if comparator and comparator not in ends and comparator in matches:
        score += COMPARATOR_SHARE * concept_weight(matches[comparator])
    if use_seeds:
        score += min(MAX_SEED, SEED_PAPER * len(candidate.seed_pmids))
    score += PAPERS_FACTOR * math.log2(1 + candidate.papers)
    links_two = len(ends) == 2 and ends <= matches.keys()
    return ScoredFinding(candidate, round(score, 4), links_two)


def select_findings(
    candidates: Sequence[Candidate],
    matches: Sequence[MatchedConcept],
    *,
    use_seeds: bool = True,
    limit: int = MAX_FINDINGS,
    min_score: float = MIN_SCORE,
) -> list[ScoredFinding]:
    """Findings that link two matched concepts come first, then by score. Without seeds, only
    findings that touch a matched concept are candidates. Two kinds are left out: a finding
    whose comparator is its own subject, such as letrozole combinations measured against
    letrozole alone, since its label would read as the subject compared with itself; and one
    whose only matched concept is the condition, such as PCOS -> BMI on a question about the
    Rotterdam criteria, since nearly every finding involves the condition."""
    by_key = {match.key: match for match in matches}
    scored = []
    for candidate in candidates:
        if candidate.comparator_key == candidate.subject_key:
            continue
        touched = {candidate.subject_key, candidate.outcome_key, candidate.comparator_key}
        matched = touched & by_key.keys()
        if matched and all(by_key[key].condition for key in matched):
            continue
        if not use_seeds and not matched:
            continue
        scored.append(score_candidate(candidate, by_key, use_seeds=use_seeds))
    ranked = sorted(
        (s for s in scored if s.score >= min_score),
        key=lambda s: (not s.links_two, -s.score, s.candidate.finding_id),
    )
    return ranked[:limit]


def stance_label(claim_type: str, stance: int | str | None) -> str:
    labels = TREATMENT_STANCES if claim_type == "treatment_effect" else ASSOCIATION_STANCES
    return labels.get(stance, "no clear direction") if stance is not None else "no clear direction"


def format_finding(number: int, finding: FindingDetail) -> str:
    lines = [
        f"Finding {number}",
        f"Subject: {finding.subject.name}",
        f"Outcome: {finding.outcome.name}",
    ]
    if finding.comparator is not None:
        lines.append(f"Compared with: {finding.comparator.name}")
    lines += [
        f"Type: {finding.claim_type.replace('_', ' ')}",
        f"Grade: {finding.grade}",
        f"Agreement: {finding.agreement:.2f}",
        f"Main direction: {stance_label(finding.claim_type, finding.direction)}",
        "Papers:",
    ]
    for paper in finding.evidence:
        found = stance_label(finding.claim_type, paper.stance)
        lines.append(f"- PMID {paper.pmid}, {paper.study_type}, {paper.year or 'year unknown'}")
        lines.append(f"  Found: {found}")
        if paper.effect_size:
            lines.append(f"  Effect size: {paper.effect_size}")
        lines.append(f'  Quote: "{paper.quote or ""}"')
        lines.append(f"  Cite as: [PMID:{paper.pmid}]")
    return "\n".join(lines)


def strong_findings(findings: Sequence[FindingDetail], matches: Sequence[MatchedConcept]) -> bool:
    """A finding backed by two or more papers that links two concepts of the question."""
    keys = {m.key for m in matches}
    return any(f.papers >= 2 and f.subject.key in keys and f.outcome.key in keys for f in findings)


def build_graph_prompt(
    question: str, findings: Sequence[FindingDetail], background: Sequence[RetrievedChunk]
) -> str:
    """Findings first, then the retrieved chunks as background."""
    parts = [f"Question: {question}"]
    if findings:
        blocks = [format_finding(n, f) for n, f in enumerate(findings, start=1)]
        parts.append("Findings:\n\n" + "\n\n".join(blocks))
    else:
        parts.append("Findings: none matched this question.")
    if background:
        parts.append("Background sources:\n\n" + format_sources(background))
    else:
        parts.append("Background sources: none.")
    return "\n\n".join(parts)


def _paper(paper: PaperEvidence) -> FindingPaper:
    return FindingPaper(
        pmid=paper.pmid,
        study_type=paper.study_type,
        year=paper.year,
        stance=paper.stance,  # type: ignore[arg-type]
        quote=paper.quote,
    )


def finding_out(finding: FindingDetail) -> FindingOut:
    supporting, contradicting, mixed = [], [], []
    for paper in finding.evidence:
        if paper.stance == "mixed":
            mixed.append(_paper(paper))
        elif paper.stance == finding.direction:
            supporting.append(_paper(paper))
        else:
            contradicting.append(_paper(paper))
    return FindingOut(
        finding_id=finding.finding_id,
        subject=finding.subject.name,
        outcome=finding.outcome.name,
        comparator=finding.comparator.name if finding.comparator else None,
        claim_type=finding.claim_type,
        grade=finding.grade,
        agreement=finding.agreement,
        direction=finding.direction,  # type: ignore[arg-type]
        supporting=supporting,
        contradicting=contradicting,
        mixed=mixed,
    )


def paper_node_id(pmid: str) -> str:
    return f"pmid:{pmid}"


def subgraph(findings: Sequence[FindingDetail]) -> Subgraph:
    """Findings, their concepts and their papers, with each paper's stance and the evidence
    links between papers."""
    nodes: dict[str, GraphNode] = {}
    edges: list[GraphEdge] = []
    links: set[tuple[str, str, str]] = set()
    for finding in findings:
        label = f"{finding.subject.name} -> {finding.outcome.name}"
        if finding.comparator is not None:
            label += f" vs {finding.comparator.name}"
        nodes.setdefault(
            finding.finding_id, GraphNode(id=finding.finding_id, kind="finding", label=label)
        )
        ends = [("subject", finding.subject), ("outcome", finding.outcome)]
        if finding.comparator is not None:
            ends.append(("comparator", finding.comparator))
        for kind, concept in ends:
            nodes.setdefault(
                concept.key, GraphNode(id=concept.key, kind="concept", label=concept.name)
            )
            edges.append(GraphEdge(source=finding.finding_id, target=concept.key, kind=kind))
        for paper in finding.evidence:
            node = paper_node_id(paper.pmid)
            nodes.setdefault(
                node,
                GraphNode(
                    id=node,
                    kind="paper",
                    label=f"PMID {paper.pmid} ({paper.study_type}, {paper.year or 'n.d.'})",
                ),
            )
            edges.append(
                GraphEdge(
                    source=node,
                    target=finding.finding_id,
                    kind="stance",
                    stance=paper.stance,  # type: ignore[arg-type]
                )
            )
        for link in finding.links:
            if link.source_pmid == link.target_pmid:
                continue
            pair = sorted((link.source_pmid, link.target_pmid))
            key = (pair[0], pair[1], link.relation)
            if key not in links:
                links.add(key)
                edges.append(
                    GraphEdge(
                        source=paper_node_id(pair[0]),
                        target=paper_node_id(pair[1]),
                        kind=link.relation,  # type: ignore[arg-type]
                    )
                )
    return Subgraph(nodes=list(nodes.values()), edges=edges)


def finding_citation(paper: PaperEvidence) -> Citation:
    return Citation(
        pmid=paper.pmid,
        title=paper.title,
        year=paper.year,
        study_type=paper.study_type,
        journal=paper.journal,
        url=PUBMED_URL.format(pmid=paper.pmid),
    )


class GraphRAGPipeline:
    """Answers a question from graded findings in the claim graph, with re-ranked vector search
    results as seeds and background."""

    def __init__(
        self,
        *,
        retriever: Retrieval,
        queries: GraphQueries,
        llm: Generator,
        prompt: Prompt,
        filler: frozenset[str],
        condition_keys: Mapping[str, str],
        matching: MatchRules | None = None,
        aliases: Callable[[str, list[ConceptName]], list[ConceptName]] | None = None,
        abstention_retry: Prompt | None = None,
        citation_verifier: bool = False,
        model_lock: AbstractContextManager[object] | None = None,
        clock: Callable[[], float] = time.perf_counter,
    ) -> None:
        self.retriever = retriever
        self.queries = queries
        self.llm = llm
        self.prompt = prompt
        self.filler = filler
        self.condition_keys = condition_keys
        self.matching = matching or MatchRules()
        self.aliases = aliases
        self.abstention_retry = abstention_retry
        self.citation_verifier = citation_verifier
        self.model_lock = model_lock if model_lock is not None else threading.Lock()
        self._clock = clock
        self._concepts: dict[str, list[ConceptName]] = {}
        self._concepts_lock = threading.Lock()

    @property
    def models(self) -> ModelNames:
        return ModelNames(
            query_encoder=self.retriever.models.query_encoder,
            reranker=self.retriever.models.reranker,
            llm=self.llm.model,
        )

    def concepts(self, condition: str) -> list[ConceptName]:
        """Loaded once per condition; a failed load is retried on the next question."""
        with self._concepts_lock:
            if condition not in self._concepts:
                concepts = self.queries.concept_names(condition)
                if self.aliases is not None:
                    concepts = self.aliases(condition, concepts)
                self._concepts[condition] = concepts
            return self._concepts[condition]

    def warm_up(self) -> None:
        with self.model_lock:
            if not self.retriever.models_loaded:
                self.retriever.warm_up()
        for condition in self.condition_keys:
            try:
                self.concepts(condition)
            except GraphUnavailableError as error:
                logger.warning("graph concepts not loaded for %s: %s", condition, error)

    def close(self) -> None:
        self.queries.close()

    def health(self, condition: str) -> list[HealthCheck]:
        try:
            findings = self.queries.check(condition)
        except GraphUnavailableError as error:
            return [HealthCheck(name="neo4j", ok=False, detail=str(error))]
        if not findings:
            return [HealthCheck(name="neo4j", ok=False, detail=f"no findings for {condition}")]
        return [HealthCheck(name="neo4j", ok=True, detail=f"{findings:,} findings")]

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
        with self.model_lock:
            retrieval = self.retriever.retrieve(question, condition, top_n=top_n, filters=filters)
        retrieved = self._clock()

        passing = [chunk for chunk in retrieval.chunks if not chunk.low_relevance]
        insufficient = bool(retrieval.insufficient_evidence)
        matches = match_concepts(
            retrieval.question,
            self.concepts(condition),
            self.filler,
            self.condition_keys.get(condition),
            self.matching,
        )
        # Seeds from a retrieval that found nothing relevant would only add noise.
        seeds = [] if insufficient else sorted({chunk.pmid for chunk in passing})
        candidates = self.queries.candidates(condition, [m.key for m in matches], seeds)
        selected = select_findings(candidates, matches, use_seeds=not insufficient)
        findings = self.queries.details([s.candidate.finding_id for s in selected])
        graphed = self._clock()

        background = passing[:MAX_BACKGROUND]
        if insufficient and not findings:
            generated = abstained()
        else:
            sources = {chunk.pmid: citation_for(chunk) for chunk in background}
            for finding in findings:
                for paper in finding.evidence:
                    sources.setdefault(paper.pmid, finding_citation(paper))
            generated = generate_answer(
                self.llm,
                self.prompt.text,
                build_graph_prompt(retrieval.question, findings, background),
                sources,
                retry=retry_note(
                    self.abstention_retry,
                    lambda: (
                        strong_findings(findings, matches)
                        or strong_sources(passing, retrieval.min_score)
                    ),
                ),
            )
        finished = self._clock()

        response = QueryResponse(
            trace_id=trace_id or uuid.uuid4().hex,
            pipeline="graph",
            question=retrieval.question,
            condition=condition,
            answer=generated.answer,
            citations=generated.citations,
            sources=retrieval.chunks,
            insufficient_evidence=generated.insufficient,
            warnings=generated.warnings,
            timings=PipelineTimings(
                retrieval_ms=(retrieved - started) * 1000,
                graph_ms=(graphed - retrieved) * 1000,
                generation_ms=(finished - graphed) * 1000,
                total_ms=(finished - started) * 1000,
                retrieval=retrieval.timings,
            ),
            usage=generated.usage,
            finish_reason=generated.finish_reason,
            prompt_version=self.prompt.id,
            models=self.models,
            findings=[finding_out(finding) for finding in findings],
            graph=subgraph(findings),
        )
        if self.citation_verifier:
            response.warnings.extend(verify_citations(response))
        return response


def alias_loader(
    config: QuestionMatchingConfig, store_for: Callable[[str], ChunkStore]
) -> Callable[[str, list[ConceptName]], list[ConceptName]]:
    """Adds PubTator3 mention texts and the configured synonyms to the concept names."""

    def load(condition: str, concepts: list[ConceptName]) -> list[ConceptName]:
        rules = config.mention_aliases
        mentions = store_for(condition).mention_names(
            types=rules.types,
            min_papers=rules.min_papers,
            min_length=rules.min_length,
            min_share=rules.min_share,
        )
        by_key = {
            entity_key(kind, identifier): names for (kind, identifier), names in mentions.items()
        }
        return with_aliases(concepts, by_key, config.synonyms)

    return load


def build_graph_pipeline(settings: Settings, vector: VectorRAGPipeline) -> GraphRAGPipeline:
    """Shares the vector pipeline's retriever, LLM client and model lock, so the models load
    once."""
    matching = load_question_matching_config()
    variants = settings.match_name_variants
    return GraphRAGPipeline(
        retriever=vector.retriever,
        queries=build_graph_queries(settings),
        llm=vector.llm,
        prompt=load_prompt("answer_graph", settings.graph_answer_prompt_version),
        filler=frozenset(load_normalization_config().filler_words),
        matching=MatchRules.from_config(matching, name_variants=variants),
        aliases=alias_loader(matching, vector.retriever.chunk_store) if variants else None,
        condition_keys={
            key: condition_concept_key(condition.mesh_id)
            for key, condition in load_conditions().items()
        },
        abstention_retry=abstention_retry_prompt(settings),
        citation_verifier=settings.citation_verifier == "warn",
        model_lock=vector.model_lock,
    )
