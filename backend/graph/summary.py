from collections import Counter

from neo4j import Driver
from pydantic import BaseModel

TOP_CONCEPTS = 15
TOP_FINDINGS = 10

NODE_COUNTS = "MATCH (n) RETURN labels(n)[0] AS name, count(*) AS count ORDER BY count DESC"
RELATIONSHIP_COUNTS = (
    "MATCH ()-[r]->() RETURN type(r) AS name, count(*) AS count ORDER BY count DESC"
)
PAPER_COUNTS = """
MATCH (p:Paper {condition: $condition})
RETURN count(p) AS papers, count {
    MATCH (q:Paper {condition: $condition}) WHERE (q)-[:MAKES_CLAIM]->() } AS with_claims
"""
CLAIM_CONCEPT_SOURCES = """
MATCH (:Paper {condition: $condition})-[:MAKES_CLAIM]->(:Claim)-[:SUBJECT|OUTCOME]->(k:Concept)
WITH DISTINCT k
RETURN sum(CASE WHEN k.key STARTS WITH 'ent:' THEN 1 ELSE 0 END) AS entity,
       sum(CASE WHEN k.key STARTS WITH 'txt:' THEN 1 ELSE 0 END) AS text
"""
TOP_ROLE_CONCEPTS = """
MATCH (p:Paper {condition: $condition})-[:MAKES_CLAIM]->(:Claim)-[r]->(k:Concept)
WHERE type(r) = $role
RETURN k.name AS name, k.key AS key, count(DISTINCT p) AS papers
ORDER BY papers DESC, name LIMIT $limit
"""
SHARED_FINDINGS = """
MATCH (p:Paper {condition: $condition})-[:MAKES_CLAIM]->(c:Claim)
WITH c.finding_key AS key, collect(c) AS claims, collect(DISTINCT p) AS papers
WHERE size(papers) >= 2
WITH key, claims, papers, head(claims) AS first
MATCH (first)-[:SUBJECT]->(s:Concept), (first)-[:OUTCOME]->(o:Concept)
RETURN key, s.name AS subject, o.name AS outcome, first.claim_type AS claim_type,
       size(papers) AS papers,
       size([c IN claims WHERE c.polarity = 1]) AS positive,
       size([c IN claims WHERE c.polarity = 0]) AS neutral,
       size([c IN claims WHERE c.polarity = -1]) AS negative,
       [p IN papers | p.study_type] AS types
ORDER BY papers DESC, key
"""


class Count(BaseModel):
    name: str
    count: int


class ConceptCount(BaseModel):
    name: str
    key: str
    papers: int


class SharedFinding(BaseModel):
    key: str
    subject: str
    outcome: str
    claim_type: str
    papers: int
    positive: int
    neutral: int
    negative: int
    study_types: list[tuple[str, int]]


class GraphSummary(BaseModel):
    nodes: list[Count]
    relationships: list[Count]
    papers: int
    papers_with_claims: int
    entity_concepts: int
    text_concepts: int
    top_subjects: list[ConceptCount]
    top_outcomes: list[ConceptCount]
    shared_findings: int
    largest_findings: list[SharedFinding]


def summarize_graph(driver: Driver, condition: str, database: str | None = None) -> GraphSummary:
    def query(text: str, **params: object) -> list[dict[str, object]]:
        records = driver.execute_query(text, params, database_=database).records
        return [record.data() for record in records]

    papers = query(PAPER_COUNTS, condition=condition)[0]
    sources = query(CLAIM_CONCEPT_SOURCES, condition=condition)[0]
    findings = query(SHARED_FINDINGS, condition=condition)

    def top(role: str) -> list[ConceptCount]:
        rows = query(TOP_ROLE_CONCEPTS, condition=condition, role=role, limit=TOP_CONCEPTS)
        return [ConceptCount.model_validate(row) for row in rows]

    return GraphSummary(
        nodes=[Count.model_validate(row) for row in query(NODE_COUNTS)],
        relationships=[Count.model_validate(row) for row in query(RELATIONSHIP_COUNTS)],
        papers=papers["papers"],
        papers_with_claims=papers["with_claims"],
        entity_concepts=sources["entity"] or 0,
        text_concepts=sources["text"] or 0,
        top_subjects=top("SUBJECT"),
        top_outcomes=top("OUTCOME"),
        shared_findings=len(findings),
        largest_findings=[
            SharedFinding.model_validate(
                {**row, "study_types": Counter(row["types"]).most_common()}
            )
            for row in findings[:TOP_FINDINGS]
        ],
    )
