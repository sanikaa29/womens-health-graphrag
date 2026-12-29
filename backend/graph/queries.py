import re
from collections.abc import Callable, Iterable, Mapping, Sequence
from typing import Any, NamedTuple, Protocol

from neo4j import Driver, GraphDatabase, ManagedTransaction, unit_of_work
from neo4j.exceptions import AuthError, Neo4jError, ServiceUnavailable, SessionExpired
from pydantic import BaseModel

from backend.config import QuestionMatchingConfig, Settings
from backend.graph.keys import ENTITY_PREFIX, entity_key
from backend.graph.normalize import content_words

STANCES: dict[str, int | str] = {"+1": 1, "0": 0, "-1": -1, "mixed": "mixed"}

CONCEPT_NAMES = """
MATCH (:Finding {condition: $condition})-[:SUBJECT|OUTCOME|COMPARATOR]->(k:Concept)
WITH DISTINCT k
RETURN k.key AS key, k.name AS name, coalesce(k.aliases, []) AS aliases
"""
CANDIDATES = """
CALL () {
  MATCH (f:Finding {condition: $condition})-[:SUBJECT|OUTCOME|COMPARATOR]->(k:Concept)
  WHERE k.key IN $keys
  RETURN f
  UNION
  MATCH (p:Paper)-[:STANCE]->(f:Finding {condition: $condition})
  WHERE p.pmid IN $pmids
  RETURN f
}
WITH DISTINCT f
MATCH (f)-[:SUBJECT]->(s:Concept)
MATCH (f)-[:OUTCOME]->(o:Concept)
OPTIONAL MATCH (f)-[:COMPARATOR]->(c:Concept)
OPTIONAL MATCH (p:Paper)-[:STANCE]->(f)
WHERE p.pmid IN $pmids
RETURN f.finding_id AS finding_id, s.key AS subject_key, o.key AS outcome_key,
       c.key AS comparator_key, f.papers AS papers, collect(DISTINCT p.pmid) AS seed_pmids
"""
DETAILS = """
UNWIND range(0, size($ids) - 1) AS position
MATCH (f:Finding {finding_id: $ids[position]})
MATCH (f)-[:SUBJECT]->(s:Concept)
MATCH (f)-[:OUTCOME]->(o:Concept)
OPTIONAL MATCH (f)-[:COMPARATOR]->(c:Concept)
CALL (f) {
  MATCH (p:Paper)-[st:STANCE]->(f)
  OPTIONAL MATCH (r:Claim {claim_id: st.representative})
  WITH p, st, r ORDER BY st.weight DESC, p.year DESC, p.pmid
  RETURN collect({
    pmid: p.pmid, title: p.title, journal: p.journal, year: p.year,
    study_type: p.study_type, stance: st.stance,
    weight: st.weight, claims: st.claims, claim_id: r.claim_id, quote: r.quote,
    sentence_id: r.sentence_id, effect_size: r.effect_size, significant: r.significant
  }) AS papers
}
CALL (f) {
  OPTIONAL MATCH (a:Claim)-[:ABOUT]->(f)
  OPTIONAL MATCH (a)-[l:SUPPORTS|CONTRADICTS]->(b:Claim)
  WHERE l.finding_id = f.finding_id
  WITH a, l, b WHERE l IS NOT NULL
  RETURN collect({
    relation: toLower(type(l)), kind: l.kind, source_claim: a.claim_id, source_pmid: a.pmid,
    target_claim: b.claim_id, target_pmid: b.pmid
  }) AS links
}
RETURN position, f {.*} AS finding, s {.key, .name} AS subject, o {.key, .name} AS outcome,
       CASE WHEN c IS NULL THEN NULL ELSE c {.key, .name} END AS comparator, papers, links
ORDER BY position
"""
CHECK = "MATCH (f:Finding {condition: $condition}) RETURN count(f) AS findings"


class GraphUnavailableError(Exception):
    """Neo4j cannot be reached, refused the credentials or did not answer in time."""


class ConceptName(BaseModel):
    key: str
    name: str
    aliases: list[str] = []


class MatchedConcept(NamedTuple):
    key: str
    name: str
    words: frozenset[str]
    partial: bool
    condition: bool


class Candidate(BaseModel):
    finding_id: str
    subject_key: str
    outcome_key: str
    comparator_key: str | None
    papers: int
    seed_pmids: list[str]


class ConceptLabel(BaseModel):
    key: str
    name: str


class PaperEvidence(BaseModel):
    pmid: str
    title: str
    journal: str | None
    year: int | None
    study_type: str
    stance: int | str
    weight: float
    claims: int
    claim_id: str | None
    quote: str | None
    sentence_id: str | None
    effect_size: str | None
    significant: bool | None


class EvidenceLink(BaseModel):
    relation: str
    kind: str | None
    source_claim: str
    source_pmid: str
    target_claim: str
    target_pmid: str


class FindingDetail(BaseModel):
    finding_id: str
    claim_type: str
    subject: ConceptLabel
    outcome: ConceptLabel
    comparator: ConceptLabel | None
    grade: str
    agreement: float
    direction: int | None
    papers: int
    weight_positive: float
    weight_null: float
    weight_negative: float
    weight_mixed: float
    evidence: list[PaperEvidence]
    links: list[EvidenceLink]


class GraphQueries(Protocol):
    def concept_names(self, condition: str) -> list[ConceptName]: ...

    def candidates(
        self, condition: str, concept_keys: Sequence[str], seed_pmids: Sequence[str]
    ) -> list[Candidate]: ...

    def details(self, finding_ids: Sequence[str]) -> list[FindingDetail]: ...

    def check(self, condition: str) -> int: ...

    def close(self) -> None: ...


def condition_concept_key(mesh_id: str) -> str:
    return entity_key("Disease", f"MESH:{mesh_id}")


class MatchRules(NamedTuple):
    """Which concept names may match a question; see config/question_matching.yaml. With
    name_variants, hyphenated words also match their joined form ("pre-eclampsia" and
    "preeclampsia")."""

    generic: frozenset[str] = frozenset()
    stopwords: frozenset[str] = frozenset()
    min_text_name_length: int = 1
    name_variants: bool = False

    @classmethod
    def from_config(
        cls, config: QuestionMatchingConfig, *, name_variants: bool = False
    ) -> "MatchRules":
        def words(values: list[str]) -> frozenset[str]:
            return content_words(" ".join(values), frozenset())

        return cls(
            generic=words(config.generic_words),
            stopwords=words(config.stopwords),
            min_text_name_length=config.min_text_name_length,
            name_variants=name_variants,
        )

    def usable(self, concept: ConceptName, name: str, name_words: frozenset[str]) -> bool:
        if not name_words - self.generic or not name_words - self.stopwords:
            return False
        linked = concept.key.startswith(f"{ENTITY_PREFIX}:")
        return linked or len(name.strip()) >= self.min_text_name_length


_HYPHEN = re.compile(r"(?<=[^\W_])-(?=[^\W_])")


def joined(text: str) -> str:
    return _HYPHEN.sub("", text)


def with_aliases(
    concepts: Sequence[ConceptName],
    by_key: Mapping[str, Sequence[str]],
    by_name: Mapping[str, Sequence[str]],
) -> list[ConceptName]:
    """Concepts with extra aliases, looked up by key and by case-insensitive name."""
    names = {name.lower(): list(aliases) for name, aliases in by_name.items()}
    extended = []
    for concept in concepts:
        extra = [*by_key.get(concept.key, ()), *names.get(concept.name.lower(), ())]
        known = {concept.name.lower(), *(a.lower() for a in concept.aliases)}
        added = []
        for alias in extra:
            if alias.lower() not in known:
                known.add(alias.lower())
                added.append(alias)
        extended.append(
            concept.model_copy(update={"aliases": [*concept.aliases, *added]}) if added else concept
        )
    return extended


def match_concepts(
    question: str,
    concepts: Iterable[ConceptName],
    filler: frozenset[str],
    condition_key: str | None = None,
    rules: MatchRules | None = None,
) -> list[MatchedConcept]:
    """Concepts whose name or an alias has all its content words in the question. A match whose
    words are a strict part of another match's is partial: in "insulin resistance", Insulin is
    partial and Insulin Resistance is not. Names the rules reject never match."""
    rules = rules or MatchRules()
    words = content_words(question, filler)
    if rules.name_variants:
        words |= content_words(joined(question), filler)
    found: list[tuple[ConceptName, frozenset[str]]] = []
    for concept in concepts:
        best: frozenset[str] = frozenset()
        for name in (concept.name, *concept.aliases):
            variants = [content_words(name, filler)]
            if rules.name_variants and joined(name) != name:
                variants.append(content_words(joined(name), filler))
            for name_words in variants:
                if (
                    rules.usable(concept, name, name_words)
                    and name_words <= words
                    and len(name_words) > len(best)
                ):
                    best = name_words
        if best:
            found.append((concept, best))
    return [
        MatchedConcept(
            key=concept.key,
            name=concept.name,
            words=matched,
            partial=any(matched < other for _, other in found),
            condition=concept.key == condition_key,
        )
        for concept, matched in sorted(found, key=lambda item: item[0].key)
    ]


def open_driver(settings: Settings) -> Driver:
    if settings.neo4j_password is None:
        raise GraphUnavailableError("NEO4J_PASSWORD is not set")
    auth = (settings.neo4j_user, settings.neo4j_password.get_secret_value())
    # Read transactions are retried on connection errors for up to 30 s by default; a question
    # should fail fast instead.
    return GraphDatabase.driver(
        settings.neo4j_uri,
        auth=auth,
        connection_timeout=settings.neo4j_connect_timeout,
        max_transaction_retry_time=settings.graph_query_timeout,
    )


class Neo4jGraphQueries:
    """Read-only queries, each in a read transaction with a server-side time limit."""

    def __init__(self, driver: Driver, *, timeout: float, database: str | None = None) -> None:
        self._driver = driver
        self._timeout = timeout
        self._database = database

    def _read(self, query: str, **parameters: Any) -> list[dict[str, Any]]:
        @unit_of_work(timeout=self._timeout)
        def work(tx: ManagedTransaction) -> list[dict[str, Any]]:
            return [record.data() for record in tx.run(query, parameters)]

        try:
            with self._driver.session(database=self._database) as session:
                return session.execute_read(work)
        except (ServiceUnavailable, SessionExpired, AuthError) as error:
            raise GraphUnavailableError(f"Neo4j is unavailable: {error}") from error
        except Neo4jError as error:
            if "TransactionTimedOut" in (error.code or ""):
                raise GraphUnavailableError(
                    f"Neo4j did not answer within {self._timeout:g} s"
                ) from error
            raise

    def concept_names(self, condition: str) -> list[ConceptName]:
        return [ConceptName(**row) for row in self._read(CONCEPT_NAMES, condition=condition)]

    def candidates(
        self, condition: str, concept_keys: Sequence[str], seed_pmids: Sequence[str]
    ) -> list[Candidate]:
        rows = self._read(
            CANDIDATES, condition=condition, keys=list(concept_keys), pmids=list(seed_pmids)
        )
        return [Candidate(**row) for row in rows]

    def details(self, finding_ids: Sequence[str]) -> list[FindingDetail]:
        if not finding_ids:
            return []
        return [detail(row) for row in self._read(DETAILS, ids=list(finding_ids))]

    def check(self, condition: str) -> int:
        return int(self._read(CHECK, condition=condition)[0]["findings"])

    def close(self) -> None:
        self._driver.close()


def detail(row: dict[str, Any]) -> FindingDetail:
    finding = row["finding"]
    return FindingDetail(
        finding_id=finding["finding_id"],
        claim_type=finding["claim_type"],
        subject=ConceptLabel(**row["subject"]),
        outcome=ConceptLabel(**row["outcome"]),
        comparator=ConceptLabel(**row["comparator"]) if row["comparator"] else None,
        grade=finding["grade"],
        agreement=finding["agreement"],
        direction=finding.get("direction"),
        papers=finding["papers"],
        weight_positive=finding["weight_positive"],
        weight_null=finding["weight_null"],
        weight_negative=finding["weight_negative"],
        weight_mixed=finding["weight_mixed"],
        evidence=[
            PaperEvidence(**{**paper, "stance": STANCES[paper["stance"]]})
            for paper in row["papers"]
        ],
        links=[EvidenceLink(**link) for link in row["links"]],
    )


def build_graph_queries(
    settings: Settings, driver_factory: Callable[[Settings], Driver] = open_driver
) -> Neo4jGraphQueries:
    return Neo4jGraphQueries(driver_factory(settings), timeout=settings.graph_query_timeout)
