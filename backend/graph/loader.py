import hashlib
import json
from collections import Counter, defaultdict
from collections.abc import Iterable, Iterator, Mapping, Sequence
from pathlib import Path
from typing import Any, NamedTuple

from neo4j import Driver
from pydantic import BaseModel

from backend.claims.linking import EntityLinker
from backend.claims.models import Claim, EntityLink
from backend.graph.keys import entity_key, finding_key, polarity, text_key
from backend.retrieval.records import StoredEntity, StoredPaper

BATCH_SIZE = 500
# Bump when the graph model changes, so that the next build reloads even if no input changed.
LOADER_VERSION = "1"
TEXT_CONCEPT_TYPE = "Text"
# Species mentions ("women", "patients") and chromosome or region numbers say nothing about
# what a paper studies.
EXCLUDED_MENTION_TYPES = frozenset({"Species", "Chromosome", "GenomicRegion"})

type Row = dict[str, Any]


class ConceptRef(NamedTuple):
    key: str
    name: str
    type: str
    identifier: str | None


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
) -> str:
    digest = hashlib.sha256()
    header = {
        "loader": LOADER_VERSION,
        "store_built_at": store_built_at,
        "weights": dict(sorted(weights.items())),
        "model": model,
        "prompt_version": prompt_version,
    }
    digest.update(json.dumps(header, sort_keys=True).encode())
    for line in sorted(claim.model_dump_json() for claim in claims):
        digest.update(line.encode())
        digest.update(b"\n")
    return digest.hexdigest()


def _entity_concept(entity: StoredEntity) -> ConceptRef:
    return ConceptRef(
        key=entity_key(entity.type, entity.identifier),
        name=entity.concept_name or entity.name,
        type=entity.type,
        identifier=entity.identifier,
    )


def resolve_concept(
    text: str, link: EntityLink | None, entities: Sequence[StoredEntity]
) -> ConceptRef:
    """The concept of a claim's subject or outcome. Claims record the linked identifier but not
    its type, which is recovered from the paper's entities; when the identifier has several
    types there, the linker's own rule picks among them."""
    if link is not None:
        candidates = [e for e in entities if e.identifier == link.identifier]
        if len(candidates) > 1:
            entity = EntityLinker(candidates).match(text) or candidates[0]
            return _entity_concept(entity)
        if candidates:
            return _entity_concept(candidates[0])
    return ConceptRef(
        key=text_key(text), name=text.strip(), type=TEXT_CONCEPT_TYPE, identifier=None
    )


class GraphRows(BaseModel):
    papers: list[Row]
    study_types: list[Row]
    concepts: list[Row]
    mentions: list[Row]
    claims: list[Row]


def build_rows(
    papers: Sequence[StoredPaper],
    entities: Mapping[str, Sequence[StoredEntity]],
    claims: Sequence[Claim],
    weights: Mapping[str, float],
) -> GraphRows:
    concepts: dict[str, ConceptRef] = {}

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
            key = add(_entity_concept(entity))
            mention_rows.append(
                {"pmid": paper.pmid, "key": key, "count": entity.count, "in_title": entity.in_title}
            )

    claim_rows: list[Row] = []
    for claim in claims:
        paper_entities = [e for e in entities.get(claim.pmid, ()) if e.type != "Species"]
        subject = add(resolve_concept(claim.subject, claim.subject_entity, paper_entities))
        outcome = add(resolve_concept(claim.outcome, claim.outcome_entity, paper_entities))
        claim_rows.append(
            {
                "claim_id": claim.claim_id,
                "pmid": claim.pmid,
                "sentence_id": claim.sentence_id,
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
                "finding_key": finding_key(claim.claim_type, subject, outcome),
                "model": claim.meta.model,
                "prompt_version": claim.meta.prompt_version,
                "subject_key": subject,
                "outcome_key": outcome,
            }
        )

    concept_rows = [concept._asdict() for concept in concepts.values()]
    return GraphRows(
        papers=paper_rows,
        study_types=study_type_rows,
        concepts=concept_rows,
        mentions=mention_rows,
        claims=claim_rows,
    )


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
SET c.name = row.name, c.type = row.type, c.identifier = row.identifier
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
SET c.pmid = row.pmid, c.sentence_id = row.sentence_id, c.quote = row.quote,
    c.claim_type = row.claim_type, c.direction = row.direction, c.polarity = row.polarity,
    c.significant = row.significant, c.effect_size = row.effect_size,
    c.comparator = row.comparator, c.population = row.population,
    c.subject_text = row.subject_text, c.outcome_text = row.outcome_text,
    c.finding_key = row.finding_key, c.model = row.model, c.prompt_version = row.prompt_version
MERGE (p)-[:MAKES_CLAIM]->(c)
MERGE (c)-[:SUBJECT]->(s)
MERGE (c)-[:OUTCOME]->(o)
"""
# CALL ... IN TRANSACTIONS needs an auto-commit transaction, so these run with session.run.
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
        """Removes the condition's papers and claims, then concepts and study types that no
        longer belong to anything. The build fingerprint goes too, so an interrupted rebuild
        is never mistaken for a finished one."""
        with self._driver.session(database=self._database) as session:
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
        return LoadCounts(
            papers=len(rows.papers),
            study_types=len(rows.study_types),
            concepts=len(rows.concepts),
            mentions=len(rows.mentions),
            claims=len(rows.claims),
        )

    def record_build(self, condition: str, value: str) -> None:
        self._driver.execute_query(
            WRITE_FINGERPRINT, condition=condition, fingerprint=value, database_=self._database
        )
