from neo4j import Driver

# IF NOT EXISTS makes every statement safe to run before each build.
SCHEMA_STATEMENTS = (
    "CREATE CONSTRAINT paper_pmid IF NOT EXISTS FOR (n:Paper) REQUIRE n.pmid IS UNIQUE",
    "CREATE CONSTRAINT claim_id IF NOT EXISTS FOR (n:Claim) REQUIRE n.claim_id IS UNIQUE",
    "CREATE CONSTRAINT concept_key IF NOT EXISTS FOR (n:Concept) REQUIRE n.key IS UNIQUE",
    "CREATE CONSTRAINT study_type_name IF NOT EXISTS FOR (n:StudyType) REQUIRE n.name IS UNIQUE",
    "CREATE CONSTRAINT graph_build_condition IF NOT EXISTS "
    "FOR (n:GraphBuild) REQUIRE n.condition IS UNIQUE",
    "CREATE INDEX claim_finding_key IF NOT EXISTS FOR (n:Claim) ON (n.finding_key)",
    "CREATE INDEX paper_year IF NOT EXISTS FOR (n:Paper) ON (n.year)",
)


def ensure_schema(driver: Driver, database: str | None = None) -> None:
    for statement in SCHEMA_STATEMENTS:
        driver.execute_query(statement, database_=database)
