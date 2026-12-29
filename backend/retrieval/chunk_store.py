import json
import sqlite3
from collections.abc import Iterable, Iterator, Mapping, Sequence
from pathlib import Path
from types import TracebackType
from typing import Self

from backend.retrieval.records import (
    Chunk,
    Sentence,
    StoredEntity,
    StoredPaper,
    StoredRelation,
)

# Keeps IN (...) lists well under SQLite's bound-parameter limit.
STORE_FILENAME = "chunk_store.sqlite"
MAX_IDS_PER_QUERY = 500

SCHEMA = """
CREATE TABLE papers (
    pmid TEXT PRIMARY KEY,
    title TEXT NOT NULL,
    abstract TEXT NOT NULL,
    year INTEGER,
    journal TEXT,
    doi TEXT,
    pmcid TEXT,
    language TEXT,
    authors TEXT NOT NULL,
    mesh TEXT NOT NULL,
    pub_types TEXT NOT NULL,
    study_type TEXT NOT NULL,
    evidence_weight REAL NOT NULL,
    tier INTEGER,
    condition TEXT NOT NULL
);

CREATE TABLE chunks (
    chunk_id TEXT PRIMARY KEY,
    pmid TEXT NOT NULL REFERENCES papers (pmid),
    section TEXT NOT NULL,
    position INTEGER NOT NULL,
    title TEXT NOT NULL,
    text TEXT NOT NULL,
    token_count INTEGER NOT NULL,
    first_sentence INTEGER NOT NULL,
    last_sentence INTEGER NOT NULL,
    UNIQUE (pmid, position),
    FOREIGN KEY (pmid, first_sentence) REFERENCES sentences (pmid, position),
    FOREIGN KEY (pmid, last_sentence) REFERENCES sentences (pmid, position)
);

CREATE TABLE sentences (
    sentence_id TEXT PRIMARY KEY,
    pmid TEXT NOT NULL REFERENCES papers (pmid),
    section TEXT,
    position INTEGER NOT NULL,
    start_char INTEGER NOT NULL,
    end_char INTEGER NOT NULL,
    text TEXT NOT NULL,
    UNIQUE (pmid, position)
);

CREATE TABLE entities (
    pmid TEXT NOT NULL REFERENCES papers (pmid),
    identifier TEXT NOT NULL,
    type TEXT NOT NULL,
    name TEXT NOT NULL,
    concept_name TEXT,
    mentions TEXT NOT NULL,
    count INTEGER NOT NULL,
    in_title INTEGER NOT NULL,
    PRIMARY KEY (pmid, type, identifier)
);
CREATE INDEX entities_by_concept ON entities (type, identifier);

CREATE TABLE relations (
    id INTEGER PRIMARY KEY,
    pmid TEXT NOT NULL REFERENCES papers (pmid),
    type TEXT NOT NULL,
    entity1 TEXT NOT NULL,
    entity2 TEXT NOT NULL,
    score REAL
);
CREATE INDEX relations_by_paper ON relations (pmid);
CREATE INDEX relations_by_entity1 ON relations (entity1);
CREATE INDEX relations_by_entity2 ON relations (entity2);

CREATE TABLE build_info (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL
);
"""

_PAPER_COLUMNS = (
    "pmid, title, abstract, year, journal, doi, pmcid, language, authors, mesh, pub_types, "
    "study_type, evidence_weight, tier, condition"
)
_CHUNK_COLUMNS = (
    "chunk_id, pmid, section, position, title, text, token_count, first_sentence, last_sentence"
)
_SENTENCE_COLUMNS = "sentence_id, pmid, section, position, start_char, end_char, text"
_ENTITY_COLUMNS = "pmid, identifier, type, name, concept_name, mentions, count, in_title"
_RELATION_COLUMNS = "pmid, type, entity1, entity2, score"
_JSON_PAPER_FIELDS = ("authors", "mesh", "pub_types")


def _placeholders(columns: str) -> str:
    return ", ".join("?" for _ in columns.split(","))


def _paper_row(paper: StoredPaper) -> tuple[object, ...]:
    values = paper.model_dump()
    for field in _JSON_PAPER_FIELDS:
        values[field] = json.dumps(values[field])
    return tuple(values[column.strip()] for column in _PAPER_COLUMNS.split(","))


def _entity_row(entity: StoredEntity) -> tuple[object, ...]:
    values = entity.model_dump()
    values["mentions"] = json.dumps(values["mentions"])
    return tuple(values[column.strip()] for column in _ENTITY_COLUMNS.split(","))


def _row(record: Chunk | Sentence | StoredRelation, columns: str) -> tuple[object, ...]:
    values = record.model_dump()
    return tuple(values[column.strip()] for column in columns.split(","))


def build_store(
    path: Path,
    *,
    papers: Iterable[StoredPaper],
    sentences: Iterable[Sentence],
    chunks: Iterable[Chunk],
    entities: Iterable[StoredEntity],
    relations: Iterable[StoredRelation],
    info: Mapping[str, str],
) -> None:
    """Writes a new store to a temporary file and moves it over path only once it is complete."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(f"{path.name}.tmp")
    tmp_path.unlink(missing_ok=True)
    try:
        connection = sqlite3.connect(tmp_path)
        try:
            connection.execute("PRAGMA foreign_keys = ON")
            connection.executescript(SCHEMA)
            with connection:
                connection.executemany(
                    f"INSERT INTO papers ({_PAPER_COLUMNS}) "
                    f"VALUES ({_placeholders(_PAPER_COLUMNS)})",
                    (_paper_row(paper) for paper in papers),
                )
                connection.executemany(
                    f"INSERT INTO sentences ({_SENTENCE_COLUMNS}) "
                    f"VALUES ({_placeholders(_SENTENCE_COLUMNS)})",
                    (_row(sentence, _SENTENCE_COLUMNS) for sentence in sentences),
                )
                connection.executemany(
                    f"INSERT INTO chunks ({_CHUNK_COLUMNS}) "
                    f"VALUES ({_placeholders(_CHUNK_COLUMNS)})",
                    (_row(chunk, _CHUNK_COLUMNS) for chunk in chunks),
                )
                connection.executemany(
                    f"INSERT INTO entities ({_ENTITY_COLUMNS}) "
                    f"VALUES ({_placeholders(_ENTITY_COLUMNS)})",
                    (_entity_row(entity) for entity in entities),
                )
                connection.executemany(
                    f"INSERT INTO relations ({_RELATION_COLUMNS}) "
                    f"VALUES ({_placeholders(_RELATION_COLUMNS)})",
                    (_row(relation, _RELATION_COLUMNS) for relation in relations),
                )
                connection.executemany(
                    "INSERT INTO build_info (key, value) VALUES (?, ?)", info.items()
                )
            connection.execute("ANALYZE")
        finally:
            connection.close()
        tmp_path.replace(path)
    finally:
        tmp_path.unlink(missing_ok=True)


class ChunkStore:
    """Read-only access to a built chunk store."""

    def __init__(self, path: Path) -> None:
        if not path.is_file():
            raise FileNotFoundError(f"chunk store not found: {path}")
        # The connection is read-only, so it can be shared across a web server's worker threads.
        self._connection = sqlite3.connect(
            f"{path.resolve().as_uri()}?mode=ro", uri=True, check_same_thread=False
        )
        self._connection.row_factory = sqlite3.Row
        self._connection.execute("PRAGMA query_only = ON")

    def close(self) -> None:
        self._connection.close()

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        self.close()

    def _rows(self, query: str, params: Sequence[object] = ()) -> list[sqlite3.Row]:
        return self._connection.execute(query, params).fetchall()

    @staticmethod
    def _paper(row: sqlite3.Row) -> StoredPaper:
        values = dict(row)
        for field in _JSON_PAPER_FIELDS:
            values[field] = json.loads(values[field])
        return StoredPaper.model_validate(values)

    @staticmethod
    def _entity(row: sqlite3.Row) -> StoredEntity:
        values = dict(row)
        values["mentions"] = json.loads(values["mentions"])
        return StoredEntity.model_validate(values)

    def get_paper(self, pmid: str) -> StoredPaper | None:
        rows = self._rows(f"SELECT {_PAPER_COLUMNS} FROM papers WHERE pmid = ?", (pmid,))
        return self._paper(rows[0]) if rows else None

    def get_chunks(self, chunk_ids: Sequence[str]) -> list[Chunk]:
        """Returns chunks in the order of chunk_ids; unknown IDs are left out."""
        found: dict[str, Chunk] = {}
        unique = list(dict.fromkeys(chunk_ids))
        for start in range(0, len(unique), MAX_IDS_PER_QUERY):
            batch = unique[start : start + MAX_IDS_PER_QUERY]
            rows = self._rows(
                f"SELECT {_CHUNK_COLUMNS} FROM chunks "
                f"WHERE chunk_id IN ({', '.join('?' for _ in batch)})",
                batch,
            )
            found.update((row["chunk_id"], Chunk.model_validate(dict(row))) for row in rows)
        return [found[chunk_id] for chunk_id in chunk_ids if chunk_id in found]

    def get_chunks_for_paper(self, pmid: str) -> list[Chunk]:
        rows = self._rows(
            f"SELECT {_CHUNK_COLUMNS} FROM chunks WHERE pmid = ? ORDER BY position", (pmid,)
        )
        return [Chunk.model_validate(dict(row)) for row in rows]

    def get_sentences(self, pmid: str) -> list[Sentence]:
        rows = self._rows(
            f"SELECT {_SENTENCE_COLUMNS} FROM sentences WHERE pmid = ? ORDER BY position", (pmid,)
        )
        return [Sentence.model_validate(dict(row)) for row in rows]

    def get_entities(self, pmid: str) -> list[StoredEntity]:
        rows = self._rows(
            f"SELECT {_ENTITY_COLUMNS} FROM entities WHERE pmid = ? ORDER BY rowid", (pmid,)
        )
        return [self._entity(row) for row in rows]

    def mention_names(
        self, *, types: Sequence[str], min_papers: int, min_length: int, min_share: float = 0.0
    ) -> dict[tuple[str, str], list[str]]:
        """How abstracts name each entity of the given types: lowercase mention texts used in at
        least min_papers papers and for no other entity, keyed by (type, identifier). With
        min_share, a text must also be tagged as the entity in at least that share of the
        papers whose title or abstract contains it, so common words such as "ovarian" drop out."""
        if not types:
            return {}
        rows = self._rows(
            f"SELECT pmid, type, identifier, mentions FROM entities "
            f"WHERE type IN ({', '.join('?' * len(types))})",
            tuple(types),
        )
        papers: dict[str, dict[tuple[str, str], set[str]]] = {}
        for row in rows:
            for mention in json.loads(row["mentions"]):
                text = " ".join(mention.lower().split())
                if len(text) >= min_length:
                    by_entity = papers.setdefault(text, {})
                    by_entity.setdefault((row["type"], row["identifier"]), set()).add(row["pmid"])
        documents = []
        if min_share > 0:
            rows = self._rows("SELECT title, abstract FROM papers")
            documents = [" ".join(f"{r['title']} {r['abstract']}".lower().split()) for r in rows]
        names: dict[tuple[str, str], list[str]] = {}
        for text, by_entity in sorted(papers.items()):
            if len(by_entity) != 1:
                continue
            ((entity, pmids),) = by_entity.items()
            if len(pmids) < min_papers:
                continue
            if min_share > 0:
                containing = sum(text in document for document in documents)
                if containing and len(pmids) / containing < min_share:
                    continue
            names.setdefault(entity, []).append(text)
        return names

    def get_relations(self, pmid: str) -> list[StoredRelation]:
        rows = self._rows(
            f"SELECT {_RELATION_COLUMNS} FROM relations WHERE pmid = ? ORDER BY id", (pmid,)
        )
        return [StoredRelation.model_validate(dict(row)) for row in rows]

    def iter_chunks(self, batch_size: int = 256) -> Iterator[list[Chunk]]:
        if batch_size < 1:
            raise ValueError("batch_size must be at least 1")
        cursor = self._connection.execute(
            f"SELECT {_CHUNK_COLUMNS} FROM chunks ORDER BY pmid, position"
        )
        try:
            while rows := cursor.fetchmany(batch_size):
                yield [Chunk.model_validate(dict(row)) for row in rows]
        finally:
            cursor.close()

    def paper_count(self) -> int:
        return self._rows("SELECT COUNT(*) AS n FROM papers")[0]["n"]

    def count_papers_mentioning(self, terms: Sequence[str]) -> int:
        """Papers whose title or abstract contains any of the terms, ignoring case."""
        if not terms:
            return 0
        patterns = [f"%{term.lower()}%" for term in terms]
        matches = " OR ".join("lower(text) LIKE ?" for _ in patterns)
        titles = " OR ".join("lower(title) LIKE ?" for _ in patterns)
        rows = self._rows(
            f"SELECT COUNT(*) AS n FROM papers WHERE ({titles}) "
            f"OR pmid IN (SELECT pmid FROM sentences WHERE {matches})",
            (*patterns, *patterns),
        )
        return rows[0]["n"]

    def study_types(self) -> dict[str, str]:
        """Study type of every paper, by PMID."""
        rows = self._rows("SELECT pmid, study_type FROM papers ORDER BY pmid")
        return {row["pmid"]: row["study_type"] for row in rows}

    def pmids_by_tier(self) -> list[str]:
        """PMIDs by tier, then newest first; papers without a tier or year come last."""
        rows = self._rows(
            "SELECT pmid FROM papers "
            "ORDER BY tier IS NULL, tier, year IS NULL, year DESC, CAST(pmid AS INTEGER) DESC"
        )
        return [row["pmid"] for row in rows]

    def build_info(self) -> dict[str, str]:
        return {row["key"]: row["value"] for row in self._rows("SELECT key, value FROM build_info")}
