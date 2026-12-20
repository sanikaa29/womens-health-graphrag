from pydantic import BaseModel


class StoredPaper(BaseModel):
    pmid: str
    title: str
    abstract: str
    year: int | None
    journal: str | None
    doi: str | None
    pmcid: str | None
    language: str | None
    authors: list[str]
    mesh: list[str]
    pub_types: list[str]
    study_type: str
    evidence_weight: float
    tier: int | None
    condition: str


class Sentence(BaseModel):
    sentence_id: str
    pmid: str
    section: str | None
    position: int
    # Character offsets into the paper's abstract: abstract[start_char:end_char] == text.
    start_char: int
    end_char: int
    text: str


class Chunk(BaseModel):
    chunk_id: str
    pmid: str
    section: str
    position: int
    title: str
    text: str
    token_count: int
    first_sentence: int
    last_sentence: int


class StoredEntity(BaseModel):
    pmid: str
    identifier: str
    type: str
    name: str
    concept_name: str | None
    mentions: list[str]
    count: int
    in_title: bool


class StoredRelation(BaseModel):
    pmid: str
    type: str
    entity1: str
    entity2: str
    score: float | None
