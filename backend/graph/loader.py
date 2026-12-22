import hashlib
import json
from collections import Counter, defaultdict
from collections.abc import Iterable, Iterator, Mapping, Sequence
from pathlib import Path
from typing import Any, NamedTuple

from neo4j import Driver
from pydantic import BaseModel, Field

from backend.claims.models import Claim
from backend.config import NormalizationConfig
from backend.graph.findings import FindingRows, finding_id
from backend.graph.keys import finding_key, polarity
from backend.graph.normalize import (
    LINK_EXCLUDED_TYPES,
    ConceptMap,
    ConceptRef,
    ConceptResolver,
    entity_concept,
    is_inactive_comparator,
)
from backend.retrieval.records import StoredEntity, StoredPaper

BATCH_SIZE = 500
# Bump when the graph model changes, so that the next build reloads even if no input changed.
LOADER_VERSION = "2"
# Species mentions ("women", "patients") and chromosome or region numbers say nothing about
# what a paper studies.
EXCLUDED_MENTION_TYPES = LINK_EXCLUDED_TYPES

type Row = dict[str, Any]


class SentencePlace(NamedTuple):
    section: str | None
    position: int


class FinishedClaims(BaseModel):
    claims: list[Claim]
    skipped: dict[str, int]


def _complete_lines(path: Path) -> list[str]:
    """Lines of a JSONL file that another process may be appending to: a last line without a
    newline is still being written and is left out."""
    if not path.exists():
        return []
    text = path.read_text(encoding="utf-8")
    lines = text.split("\n")
    # The piece after the final newline is empty when the file ends cleanly.
    return [line for line in lines[:-1] if line.strip()]


def read_finished_claims(
    claims_path: Path, runs_path: Path, model: str, prompt_version: str
) -> FinishedClaims:
    """Claims of papers whose extraction finished for this model and prompt version. Runs are
    read before claims, so a paper that finishes in between is left for the next build."""
    finished = set()
    for line in _complete_lines(runs_path):
        run = json.loads(line)
        if run["status"] == "ok":
            finished.add((run["pmid"], run["model"], run["prompt_version"]))
    claims: list[Claim] = []
    skipped: Counter[str] = Counter()
    for line in _complete_lines(claims_path):
        claim = Claim.model_validate_json(line)
        if claim.meta.model != model:
            skipped["other model"] += 1
        elif claim.meta.prompt_version != prompt_version:
            skipped["other prompt version"] += 1
        elif (claim.pmid, model, prompt_version) not in finished:
            skipped["unfinished paper"] += 1
        else:
            claims.append(claim)
    return FinishedClaims(claims=claims, skipped=dict(skipped))


def fingerprint(
    *,
    store_built_at: str,
    weights: Mapping[str, float],
    model: str,
    prompt_version: str,
    claims: Sequence[Claim],
    rules: Mapping[str, Any] | None = None,
) -> str:
    """Rules holds every other setting that shapes the graph: normalization, overrides,
    grading and the embedding model."""
    digest = hashlib.sha256()
    header = {
        "loader": LOADER_VERSION,
        "store_built_at": store_built_at,
        "weights": dict(sorted(weights.items())),
        "model": model,
        "prompt_version": prompt_version,
        "rules": rules or {},
    }
    digest.update(json.dumps(header, sort_keys=True).encode())
    for line in sorted(claim.model_dump_json() for claim in claims):
        digest.update(line.encode())
        digest.update(b"\n")
    return digest.hexdigest()


class GraphRows(BaseModel):
    papers: list[Row]
    study_types: list[Row]
    concepts: list[Row]
    mentions: list[Row]
    claims: list[Row]
    findings: list[Row] = Field(default_factory=list)
    stances: list[Row] = Field(default_factory=list)
    supports: list[Row] = Field(default_factory=list)
    contradicts: list[Row] = Field(default_factory=list)


def build_rows(
    papers: Sequence[StoredPaper],
    entities: Mapping[str, Sequence[StoredEntity]],
    claims: Sequence[Claim],
    weights: Mapping[str, float],
    rules: NormalizationConfig,
    places: Mapping[str, SentencePlace] | None = None,
    text_concepts: Sequence[str] = (),
) -> GraphRows:
    """Papers, their entity mentions and their claims, each claim with the concepts its
    subject, outcome and, for a treatment measured against another treatment, comparator
    resolve to."""
    concepts: dict[str, ConceptRef] = {}
    places = places or {}
    filler = frozenset(rules.filler_words)

    def add(concept: ConceptRef) -> str:
        concepts.setdefault(concept.key, concept)
        return concept.key

    paper_rows = [
        {
            "pmid": p.pmid,
            "title": p.title,
            "year": p.year,
            "journal": p.journal,
            "study_type": p.study_type,
            "evidence_weight": p.evidence_weight,
            "tier": p.tier,
            "condition": p.condition,
        }
        for p in papers
    ]
    study_types = sorted({p.study_type for p in papers})
    study_type_rows = [
        {"name": name, "weight": weights.get(name, weights["default"])} for name in study_types
    ]

    mention_rows: list[Row] = []
    for paper in papers:
        for entity in entities.get(paper.pmid, ()):
            if entity.type in EXCLUDED_MENTION_TYPES:
                continue
            key = add(entity_concept(entity))
            mention_rows.append(
                {"pmid": paper.pmid, "key": key, "count": entity.count, "in_title": entity.in_title}
            )

    resolvers: dict[str, ConceptResolver] = {}
    claim_rows: list[Row] = []
    for claim in claims:
        if claim.pmid not in resolvers:
            resolvers[claim.pmid] = ConceptResolver(
                entities.get(claim.pmid, ()),
                filler,
                pmid=claim.pmid,
                generic_labels=rules.generic_labels,
                text_concepts=text_concepts,
            )
        resolver = resolvers[claim.pmid]
        treatment = claim.claim_type == "treatment_effect"
        subject = add(resolver.resolve(claim.subject, combination_is_text=treatment))
        outcome = add(resolver.resolve(claim.outcome))
        active = treatment and not is_inactive_comparator(claim.comparator, rules)
        comparator = (
            add(resolver.resolve(claim.comparator, combination_is_text=True))
            if active and claim.comparator
            else None
        )
        place = places.get(claim.sentence_id)
        claim_rows.append(
            {
                "claim_id": claim.claim_id,
                "pmid": claim.pmid,
                "sentence_id": claim.sentence_id,
                "section": place.section if place else None,
                "position": place.position if place else None,
                "quote": claim.quote,
                "claim_type": claim.claim_type,
                "direction": claim.direction,
                "polarity": polarity(claim.direction),
                "significant": claim.significant,
                "effect_size": claim.effect_size,
                "comparator": claim.comparator,
                "population": claim.population,
                "subject_text": claim.subject,
                "outcome_text": claim.outcome,
                "finding_key": finding_key(claim.claim_type, subject, outcome, comparator),
                "model": claim.meta.model,
                "prompt_version": claim.meta.prompt_version,
                "subject_key": subject,
                "outcome_key": outcome,
                "comparator_key": comparator,
            }
        )

    concept_rows = [
        {**concept._asdict(), "canonical_key": concept.key, "aliases": [], "alias_keys": []}
        for concept in concepts.values()
    ]
    return GraphRows(
        papers=paper_rows,
        study_types=study_type_rows,
        concepts=concept_rows,
        mentions=mention_rows,
        claims=claim_rows,
    )


CLAIM_CONCEPT_FIELDS = ("subject_key", "outcome_key", "comparator_key")


def claim_concepts(rows: GraphRows) -> tuple[list[ConceptRef], Counter[str]]:
    """The concepts claims name, with how many claims name each."""
    usage: Counter[str] = Counter(
        claim[field] for claim in rows.claims for field in CLAIM_CONCEPT_FIELDS if claim[field]
    )
    concepts = [
        ConceptRef(c["key"], c["name"], c["type"], c["identifier"])
        for c in rows.concepts
        if c["key"] in usage
    ]
    return concepts, usage


def entity_names(entities: Iterable[StoredEntity]) -> dict[str, set[str]]:
    """Every name each entity concept goes by across papers: its PubTator3 names and the
    mentions it was tagged on."""
    names: dict[str, set[str]] = defaultdict(set)
    for entity in entities:
        key = entity_concept(entity).key
        names[key].update(m for m in (entity.name, entity.concept_name, *entity.mentions) if m)
    return names


def apply_concept_map(rows: GraphRows, concept_map: ConceptMap, condition: str) -> GraphRows:
    """Canonical keys and aliases on concepts, and canonical concepts and findings on claims."""
    concepts = [*rows.concepts]
    known = {c["key"] for c in concepts}
    for ref in concept_map.added:
        if ref.key not in known:
            concepts.append(ref._asdict())
    names = {c["key"]: c["name"] for c in concepts}
    members: dict[str, list[str]] = defaultdict(list)
    for key, canonical in concept_map.canonical.items():
        if key != canonical:
            members[canonical].append(key)
    concept_rows = [
        {
            **c,
            "canonical_key": concept_map.of(c["key"]),
            "merge_source": concept_map.source(c["key"]),
            "alias_keys": sorted(members.get(c["key"], [])),
            "aliases": sorted({names[k] for k in members.get(c["key"], [])} - {c["name"]}),
        }
        for c in concepts
    ]

    claim_rows: list[Row] = []
    for claim in rows.claims:
        subject = concept_map.of(claim["subject_key"])
        outcome = concept_map.of(claim["outcome_key"])
        comparator = concept_map.of(claim["comparator_key"]) if claim["comparator_key"] else None
        key = finding_key(claim["claim_type"], subject, outcome, comparator)
        claim_rows.append(
            {
                **claim,
                "canonical_subject_key": subject,
                "canonical_outcome_key": outcome,
                "canonical_comparator_key": comparator,
                "canonical_finding_key": key,
                "finding_id": finding_id(condition, key),
            }
        )
    return rows.model_copy(update={"concepts": concept_rows, "claims": claim_rows})


def with_findings(rows: GraphRows, findings: FindingRows) -> GraphRows:
    return rows.model_copy(update=findings.model_dump())


def group_entities(entities: Iterable[StoredEntity]) -> dict[str, list[StoredEntity]]:
    grouped: dict[str, list[StoredEntity]] = defaultdict(list)
    for entity in entities:
        grouped[entity.pmid].append(entity)
    return grouped


def batches(rows: Sequence[Row], size: int = BATCH_SIZE) -> Iterator[list[Row]]:
    for start in range(0, len(rows), size):
        yield list(rows[start : start + size])


MERGE_STUDY_TYPES = """
UNWIND $rows AS row
MERGE (t:StudyType {name: row.name})
SET t.weight = row.weight
"""
MERGE_PAPERS = """
UNWIND $rows AS row
MERGE (p:Paper {pmid: row.pmid})
SET p.title = row.title, p.year = row.year, p.journal = row.journal,
    p.study_type = row.study_type, p.evidence_weight = row.evidence_weight,
    p.tier = row.tier, p.condition = row.condition
WITH p, row
MATCH (t:StudyType {name: row.study_type})
MERGE (p)-[:IS_TYPE]->(t)
"""
MERGE_CONCEPTS = """
UNWIND $rows AS row
MERGE (c:Concept {key: row.key})
SET c.name = row.name, c.type = row.type, c.identifier = row.identifier,
    c.canonical_key = row.canonical_key, c.merge_source = row.merge_source,
    c.aliases = row.aliases, c.alias_keys = row.alias_keys
"""
MERGE_MENTIONS = """
UNWIND $rows AS row
MATCH (p:Paper {pmid: row.pmid})
MATCH (c:Concept {key: row.key})
MERGE (p)-[m:MENTIONS]->(c)
SET m.count = row.count, m.in_title = row.in_title
"""
MERGE_CLAIMS = """
UNWIND $rows AS row
MATCH (p:Paper {pmid: row.pmid})
MATCH (s:Concept {key: row.subject_key})
MATCH (o:Concept {key: row.outcome_key})
MERGE (c:Claim {claim_id: row.claim_id})
SET c.pmid = row.pmid, c.sentence_id = row.sentence_id, c.section = row.section,
    c.position = row.position, c.quote = row.quote,
    c.claim_type = row.claim_type, c.direction = row.direction, c.polarity = row.polarity,
    c.significant = row.significant, c.effect_size = row.effect_size,
    c.comparator = row.comparator, c.population = row.population,
    c.subject_text = row.subject_text, c.outcome_text = row.outcome_text,
    c.finding_key = row.finding_key, c.finding_id = row.finding_id,
    c.comparator_key = row.comparator_key, c.model = row.model,
    c.prompt_version = row.prompt_version
MERGE (p)-[:MAKES_CLAIM]->(c)
MERGE (c)-[:SUBJECT]->(s)
MERGE (c)-[:OUTCOME]->(o)
"""
MERGE_CLAIM_COMPARATORS = """
UNWIND $rows AS row
MATCH (c:Claim {claim_id: row.claim_id})
MATCH (k:Concept {key: row.comparator_key})
MERGE (c)-[:COMPARATOR]->(k)
"""
MERGE_FINDINGS = """
UNWIND $rows AS row
MATCH (s:Concept {key: row.subject_key})
MATCH (o:Concept {key: row.outcome_key})
MERGE (f:Finding {finding_id: row.finding_id})
SET f.key = row.key, f.condition = row.condition, f.claim_type = row.claim_type,
    f.papers = row.papers, f.claims = row.claims,
    f.weight_positive = row.weight_positive, f.weight_null = row.weight_null,
    f.weight_negative = row.weight_negative, f.weight_mixed = row.weight_mixed,
    f.papers_positive = row.papers_positive, f.papers_null = row.papers_null,
    f.papers_negative = row.papers_negative, f.papers_mixed = row.papers_mixed,
    f.direction = row.direction, f.agreement = row.agreement,
    f.contested_weight = row.contested_weight, f.grade = row.grade
MERGE (f)-[:SUBJECT]->(s)
MERGE (f)-[:OUTCOME]->(o)
"""
MERGE_FINDING_COMPARATORS = """
UNWIND $rows AS row
MATCH (f:Finding {finding_id: row.finding_id})
MATCH (k:Concept {key: row.comparator_key})
MERGE (f)-[:COMPARATOR]->(k)
"""
MERGE_ABOUT = """
UNWIND $rows AS row
MATCH (c:Claim {claim_id: row.claim_id})
MATCH (f:Finding {finding_id: row.finding_id})
MERGE (c)-[:ABOUT]->(f)
"""
MERGE_STANCES = """
UNWIND $rows AS row
MATCH (p:Paper {pmid: row.pmid})
MATCH (f:Finding {finding_id: row.finding_id})
MERGE (p)-[s:STANCE]->(f)
SET s.stance = row.stance, s.polarity = row.polarity, s.weight = row.weight,
    s.significance_stated = row.significance_stated, s.claims = row.claims,
    s.representative = row.representative
"""
MERGE_SUPPORTS = """
UNWIND $rows AS row
MATCH (a:Claim {claim_id: row.source})
MATCH (b:Claim {claim_id: row.target})
MERGE (a)-[r:SUPPORTS]->(b)
SET r.finding_id = row.finding_id
"""
MERGE_CONTRADICTS = """
UNWIND $rows AS row
MATCH (a:Claim {claim_id: row.source})
MATCH (b:Claim {claim_id: row.target})
MERGE (a)-[r:CONTRADICTS]->(b)
SET r.finding_id = row.finding_id, r.kind = row.kind
"""
# CALL ... IN TRANSACTIONS needs an auto-commit transaction, so these run with session.run.
DELETE_FINDINGS = """
MATCH (f:Finding {condition: $condition})
CALL (f) { DETACH DELETE f } IN TRANSACTIONS OF 1000 ROWS
"""
DELETE_CLAIMS = """
MATCH (:Paper {condition: $condition})-[:MAKES_CLAIM]->(c:Claim)
CALL (c) { DETACH DELETE c } IN TRANSACTIONS OF 1000 ROWS
"""
DELETE_PAPERS = """
MATCH (p:Paper {condition: $condition})
CALL (p) { DETACH DELETE p } IN TRANSACTIONS OF 1000 ROWS
"""
DELETE_ORPHANS = """
MATCH (n) WHERE (n:Concept OR n:StudyType) AND NOT (n)--()
CALL (n) { DELETE n } IN TRANSACTIONS OF 1000 ROWS
"""
READ_FINGERPRINT = "MATCH (b:GraphBuild {condition: $condition}) RETURN b.fingerprint AS value"
WRITE_FINGERPRINT = """
MERGE (b:GraphBuild {condition: $condition})
SET b.fingerprint = $fingerprint, b.built_at = datetime()
"""


class LoadCounts(BaseModel):
    papers: int
    study_types: int
    concepts: int
    mentions: int
    claims: int
    findings: int = 0
    stances: int = 0
    supports: int = 0
    contradicts: int = 0


class GraphWriter:
    def __init__(self, driver: Driver, database: str | None = None) -> None:
        self._driver = driver
        self._database = database

    def stored_fingerprint(self, condition: str) -> str | None:
        records = self._driver.execute_query(
            READ_FINGERPRINT, condition=condition, database_=self._database
        ).records
        return records[0]["value"] if records else None

    def clear_condition(self, condition: str) -> None:
        """Removes the condition's findings, papers and claims. The build fingerprint goes too,
        so an interrupted rebuild is never mistaken for a finished one."""
        with self._driver.session(database=self._database) as session:
            session.run(DELETE_FINDINGS, condition=condition).consume()
            session.run(DELETE_CLAIMS, condition=condition).consume()
            session.run(DELETE_PAPERS, condition=condition).consume()
            session.run(
                "MATCH (b:GraphBuild {condition: $condition}) DELETE b", condition=condition
            ).consume()

    def remove_orphans(self) -> None:
        with self._driver.session(database=self._database) as session:
            session.run(DELETE_ORPHANS).consume()

    def _write(self, query: str, rows: Sequence[Row]) -> None:
        for batch in batches(rows):
            self._driver.execute_query(query, rows=batch, database_=self._database)

    def load(self, rows: GraphRows) -> LoadCounts:
        self._write(MERGE_STUDY_TYPES, rows.study_types)
        self._write(MERGE_PAPERS, rows.papers)
        self._write(MERGE_CONCEPTS, rows.concepts)
        self._write(MERGE_MENTIONS, rows.mentions)
        self._write(MERGE_CLAIMS, rows.claims)
        self._write(MERGE_CLAIM_COMPARATORS, [c for c in rows.claims if c["comparator_key"]])
        self._write(MERGE_FINDINGS, rows.findings)
        self._write(MERGE_FINDING_COMPARATORS, [f for f in rows.findings if f["comparator_key"]])
        self._write(MERGE_ABOUT, [c for c in rows.claims if c.get("finding_id")])
        self._write(MERGE_STANCES, rows.stances)
        self._write(MERGE_SUPPORTS, rows.supports)
        self._write(MERGE_CONTRADICTS, rows.contradicts)
        return LoadCounts(
            papers=len(rows.papers),
            study_types=len(rows.study_types),
            concepts=len(rows.concepts),
            mentions=len(rows.mentions),
            claims=len(rows.claims),
            findings=len(rows.findings),
            stances=len(rows.stances),
            supports=len(rows.supports),
            contradicts=len(rows.contradicts),
        )

    def record_build(self, condition: str, value: str) -> None:
        self._driver.execute_query(
            WRITE_FINGERPRINT, condition=condition, fingerprint=value, database_=self._database
        )
