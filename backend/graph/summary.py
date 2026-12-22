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
CLAIM_CONCEPTS = """
MATCH (:Paper {condition: $condition})-[:MAKES_CLAIM]->(:Claim)
      -[:SUBJECT|OUTCOME|COMPARATOR]->(k:Concept)
WITH DISTINCT k
RETURN sum(CASE WHEN k.key STARTS WITH 'ent:' THEN 1 ELSE 0 END) AS entity,
       sum(CASE WHEN k.key STARTS WITH 'txt:' THEN 1 ELSE 0 END) AS text,
       sum(CASE WHEN k.merge_source = 'auto' THEN 1 ELSE 0 END) AS merged_auto,
       sum(CASE WHEN k.merge_source = 'override' THEN 1 ELSE 0 END) AS merged_override
"""
TOP_ROLE_CONCEPTS = """
MATCH (f:Finding {condition: $condition})-[r]->(k:Concept)
WHERE type(r) = $role
MATCH (p:Paper)-[:STANCE]->(f)
RETURN k.name AS name, k.key AS key, count(DISTINCT p) AS papers
ORDER BY papers DESC, name LIMIT $limit
"""
SHARED_BEFORE_MERGES = """
MATCH (p:Paper {condition: $condition})-[:MAKES_CLAIM]->(c:Claim)
WITH c.finding_key AS key, count(DISTINCT p) AS papers
WHERE papers >= 2
RETURN count(key) AS count
"""
SHARED_AFTER_MERGES = """
MATCH (f:Finding {condition: $condition}) WHERE f.papers >= 2 RETURN count(f) AS count
"""
LINK_COUNTS = """
MATCH (:Claim)-[r:SUPPORTS|CONTRADICTS]->(:Claim)
WHERE r.finding_id STARTS WITH $prefix
RETURN type(r) + coalesce(' ' + r.kind, '') AS name, count(*) AS count ORDER BY name
"""
GRADE_COUNTS = """
MATCH (f:Finding {condition: $condition})
RETURN f.grade AS grade, count(*) AS findings,
       sum(CASE WHEN f.papers >= 2 THEN 1 ELSE 0 END) AS shared
"""
FINDING_DETAILS = """
MATCH (f:Finding {condition: $condition})
WHERE {where}
WITH f ORDER BY {order} LIMIT $limit
MATCH (f)-[:SUBJECT]->(s:Concept), (f)-[:OUTCOME]->(o:Concept)
OPTIONAL MATCH (f)-[:COMPARATOR]->(k:Concept)
CALL (f) {
    MATCH (p:Paper)-[st:STANCE]->(f)
    RETURN collect({pmid: p.pmid, stance: st.stance, study_type: p.study_type,
                    weight: st.weight}) AS stances
}
RETURN f.key AS key, s.name AS subject, o.name AS outcome, k.name AS comparator,
       f.claim_type AS claim_type, f.papers AS papers, f.grade AS grade,
       f.agreement AS agreement, f.weight_positive AS weight_positive,
       f.weight_null AS weight_null, f.weight_negative AS weight_negative,
       f.weight_mixed AS weight_mixed, f.contested_weight AS contested_weight, stances
"""
LARGEST_FINDINGS = FINDING_DETAILS.replace("{where}", "f.papers >= 2").replace(
    "{order}", "f.papers DESC, f.key"
)
# A paper whose own claims disagree is not contested evidence on its own: at least two papers.
CONTESTED_FINDINGS = FINDING_DETAILS.replace(
    "{where}", "f.contested_weight > 0 AND f.papers >= 2"
).replace("{order}", "f.contested_weight DESC, f.papers DESC, f.key")


class Count(BaseModel):
    name: str
    count: int


class ConceptCount(BaseModel):
    name: str
    key: str
    papers: int


class PaperStance(BaseModel):
    pmid: str
    stance: str
    study_type: str
    weight: float


class FindingDetail(BaseModel):
    key: str
    subject: str
    outcome: str
    comparator: str | None
    claim_type: str
    papers: int
    grade: str
    agreement: float
    weight_positive: float
    weight_null: float
    weight_negative: float
    weight_mixed: float
    contested_weight: float
    stances: list[PaperStance]


class GradeCount(BaseModel):
    grade: str
    findings: int
    shared: int


class GraphSummary(BaseModel):
    nodes: list[Count]
    relationships: list[Count]
    papers: int
    papers_with_claims: int
    entity_concepts: int
    text_concepts: int
    merged_auto: int
    merged_override: int
    top_subjects: list[ConceptCount]
    top_outcomes: list[ConceptCount]
    shared_before_merges: int
    shared_findings: int
    links: list[Count]
    grades: list[GradeCount]
    largest_findings: list[FindingDetail]
    contested_findings: list[FindingDetail]


GRADE_ORDER = ("High", "Moderate", "Low", "Conflicting")


def summarize_graph(driver: Driver, condition: str, database: str | None = None) -> GraphSummary:
    def query(text: str, **params: object) -> list[dict[str, object]]:
        records = driver.execute_query(text, params, database_=database).records
        return [record.data() for record in records]

    papers = query(PAPER_COUNTS, condition=condition)[0]
    concepts = query(CLAIM_CONCEPTS, condition=condition)[0]

    def top(role: str) -> list[ConceptCount]:
        rows = query(TOP_ROLE_CONCEPTS, condition=condition, role=role, limit=TOP_CONCEPTS)
        return [ConceptCount.model_validate(row) for row in rows]

    def details(text: str) -> list[FindingDetail]:
        rows = query(text, condition=condition, limit=TOP_FINDINGS)
        return [FindingDetail.model_validate(row) for row in rows]

    grades = [GradeCount.model_validate(row) for row in query(GRADE_COUNTS, condition=condition)]
    grades.sort(key=lambda g: GRADE_ORDER.index(g.grade) if g.grade in GRADE_ORDER else 99)
    return GraphSummary(
        nodes=[Count.model_validate(row) for row in query(NODE_COUNTS)],
        relationships=[Count.model_validate(row) for row in query(RELATIONSHIP_COUNTS)],
        papers=papers["papers"],
        papers_with_claims=papers["with_claims"],
        entity_concepts=concepts["entity"] or 0,
        text_concepts=concepts["text"] or 0,
        merged_auto=concepts["merged_auto"] or 0,
        merged_override=concepts["merged_override"] or 0,
        top_subjects=top("SUBJECT"),
        top_outcomes=top("OUTCOME"),
        shared_before_merges=query(SHARED_BEFORE_MERGES, condition=condition)[0]["count"],
        shared_findings=query(SHARED_AFTER_MERGES, condition=condition)[0]["count"],
        links=[Count.model_validate(row) for row in query(LINK_COUNTS, prefix=f"{condition}:")],
        grades=grades,
        largest_findings=details(LARGEST_FINDINGS),
        contested_findings=details(CONTESTED_FINDINGS),
    )
