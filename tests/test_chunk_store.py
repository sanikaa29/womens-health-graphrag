import sqlite3
from pathlib import Path
from typing import Any

import pytest

from backend.retrieval.chunk_store import MAX_IDS_PER_QUERY, ChunkStore, build_store
from backend.retrieval.records import (
    Chunk,
    Sentence,
    StoredEntity,
    StoredPaper,
    StoredRelation,
)


def paper(pmid: str) -> StoredPaper:
    return StoredPaper(
        pmid=pmid,
        title=f"Title {pmid}",
        abstract="First sentence. Second sentence.",
        year=2024,
        journal="Journal",
        doi=None,
        pmcid=None,
        language="eng",
        authors=["Ada Lovelace", "Alan Turing"],
        mesh=["Polycystic Ovary Syndrome", "Metformin"],
        pub_types=["Journal Article"],
        study_type="RCT",
        evidence_weight=0.8,
        tier=2,
        condition="pcos",
    )


def sentences(pmid: str) -> list[Sentence]:
    return [
        Sentence(
            sentence_id=f"{pmid}:s0",
            pmid=pmid,
            section=None,
            position=0,
            start_char=0,
            end_char=15,
            text="First sentence.",
        ),
        Sentence(
            sentence_id=f"{pmid}:s1",
            pmid=pmid,
            section=None,
            position=1,
            start_char=16,
            end_char=32,
            text="Second sentence.",
        ),
    ]


def chunk(pmid: str, position: int, sentence: int | None = None) -> Chunk:
    sentence = position if sentence is None else sentence
    return Chunk(
        chunk_id=f"{pmid}:abstract:{position}",
        pmid=pmid,
        section="abstract",
        position=position,
        title=f"Title {pmid}",
        text=f"Chunk {position} of {pmid}",
        token_count=10 + position,
        first_sentence=sentence,
        last_sentence=sentence,
    )


ENTITIES = [
    StoredEntity(
        pmid="1",
        identifier="MESH:D011085",
        type="Disease",
        name="PCOS",
        concept_name="Polycystic Ovary Syndrome",
        mentions=["PCOS", "polycystic ovary syndrome"],
        count=4,
        in_title=True,
    ),
    StoredEntity(
        pmid="1",
        identifier="MESH:D008687",
        type="Chemical",
        name="metformin",
        concept_name=None,
        mentions=["metformin"],
        count=9,
        in_title=False,
    ),
]
RELATIONS = [
    StoredRelation(
        pmid="1",
        type="Negative_Correlation",
        entity1="MESH:D008687",
        entity2="MESH:D011085",
        score=0.9,
    ),
    StoredRelation(
        pmid="1", type="Association", entity1="MESH:D011085", entity2="5468", score=None
    ),
]


def contents(**overrides: Any) -> dict[str, Any]:
    values: dict[str, Any] = {
        "papers": [paper("1"), paper("2")],
        "sentences": sentences("1") + sentences("2"),
        "chunks": [chunk("1", 0), chunk("1", 1), chunk("2", 0)],
        "entities": ENTITIES,
        "relations": RELATIONS,
        "info": {"summary": "{}", "tokenizer": "test-tokenizer"},
    }
    values.update(overrides)
    return values


@pytest.fixture
def store_path(tmp_path: Path) -> Path:
    path = tmp_path / "store" / "chunk_store.sqlite"
    build_store(path, **contents())
    return path


@pytest.fixture
def store(store_path: Path) -> ChunkStore:
    with ChunkStore(store_path) as opened:
        yield opened


def test_get_paper_round_trips_list_fields(store: ChunkStore) -> None:
    assert store.get_paper("1") == paper("1")
    assert store.get_paper("404") is None


def test_get_chunks_keeps_requested_order_and_skips_unknown_ids(store: ChunkStore) -> None:
    found = store.get_chunks(["2:abstract:0", "missing", "1:abstract:1", "1:abstract:0"])
    assert [c.chunk_id for c in found] == ["2:abstract:0", "1:abstract:1", "1:abstract:0"]
    assert found[1] == chunk("1", 1)
    assert store.get_chunks([]) == []


def test_get_chunks_with_more_ids_than_one_query_holds(store: ChunkStore) -> None:
    ids = [f"unknown:{i}" for i in range(MAX_IDS_PER_QUERY * 2)] + ["1:abstract:0"]
    assert [c.chunk_id for c in store.get_chunks(ids)] == ["1:abstract:0"]


def test_get_chunks_for_paper(store: ChunkStore) -> None:
    assert store.get_chunks_for_paper("1") == [chunk("1", 0), chunk("1", 1)]
    assert store.get_chunks_for_paper("404") == []


def test_get_sentences(store: ChunkStore) -> None:
    assert store.get_sentences("2") == sentences("2")


def test_get_entities_and_relations(store: ChunkStore) -> None:
    assert store.get_entities("1") == ENTITIES
    assert store.get_relations("1") == RELATIONS
    assert store.get_entities("2") == []
    assert store.get_relations("2") == []


def test_iter_chunks_in_batches(store: ChunkStore) -> None:
    batches = list(store.iter_chunks(batch_size=2))
    assert [[c.chunk_id for c in batch] for batch in batches] == [
        ["1:abstract:0", "1:abstract:1"],
        ["2:abstract:0"],
    ]
    with pytest.raises(ValueError, match="batch_size"):
        next(store.iter_chunks(batch_size=0))


def test_build_info(store: ChunkStore) -> None:
    assert store.build_info() == {"summary": "{}", "tokenizer": "test-tokenizer"}


def test_connection_is_read_only(store: ChunkStore) -> None:
    with pytest.raises(sqlite3.OperationalError, match=r"readonly|read-only|query_only"):
        store._connection.execute("DELETE FROM papers")


def test_missing_store(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        ChunkStore(tmp_path / "missing.sqlite")


def test_schema_has_lookup_indexes(store_path: Path) -> None:
    connection = sqlite3.connect(store_path)
    leading_columns = {
        (table, tuple(column[2] for column in connection.execute(f"PRAGMA index_info('{name}')")))
        for table in ("chunks", "sentences", "entities", "relations")
        for _, name, *_ in connection.execute(f"PRAGMA index_list('{table}')")
    }
    connection.close()
    for table, columns in [
        ("chunks", ("chunk_id",)),
        ("chunks", ("pmid", "position")),
        ("sentences", ("pmid", "position")),
        ("entities", ("pmid", "type", "identifier")),
        ("entities", ("type", "identifier")),
        ("relations", ("pmid",)),
        ("relations", ("entity1",)),
        ("relations", ("entity2",)),
    ]:
        assert (table, columns) in leading_columns


@pytest.mark.parametrize(
    "orphan",
    [
        {"chunks": [chunk("9", 0)]},
        {"sentences": sentences("9")},
        {"chunks": [chunk("1", 0, sentence=7)]},
        {"entities": [ENTITIES[0].model_copy(update={"pmid": "9"})]},
        {"relations": [RELATIONS[0].model_copy(update={"pmid": "9"})]},
    ],
    ids=["chunk", "sentence", "chunk-sentence", "entity", "relation"],
)
def test_records_must_belong_to_existing_papers(tmp_path: Path, orphan: dict[str, Any]) -> None:
    path = tmp_path / "chunk_store.sqlite"
    with pytest.raises(sqlite3.IntegrityError, match="FOREIGN KEY"):
        build_store(path, **contents(**orphan))
    assert not path.exists()
    assert list(tmp_path.iterdir()) == []


def test_failed_build_leaves_the_previous_store_untouched(store_path: Path) -> None:
    before = store_path.read_bytes()
    with pytest.raises(sqlite3.IntegrityError):
        build_store(store_path, **contents(chunks=[chunk("9", 0)]))

    assert store_path.read_bytes() == before
    assert sorted(p.name for p in store_path.parent.iterdir()) == ["chunk_store.sqlite"]


def test_rebuild_replaces_the_store(store_path: Path) -> None:
    build_store(store_path, **contents(papers=[paper("1")], sentences=sentences("1"), chunks=[]))
    with ChunkStore(store_path) as store:
        assert store.get_paper("2") is None
        assert list(store.iter_chunks()) == []
    assert sorted(p.name for p in store_path.parent.iterdir()) == ["chunk_store.sqlite"]


def test_paper_count(store: ChunkStore) -> None:
    assert store.paper_count() == 2


def test_study_types(store: ChunkStore) -> None:
    assert store.study_types() == {"1": "RCT", "2": "RCT"}


def test_pmids_by_tier_puts_newest_first_within_each_tier(store_path: Path) -> None:
    def ranked(pmid: str, tier: int | None, year: int | None) -> StoredPaper:
        return paper(pmid).model_copy(update={"tier": tier, "year": year})

    papers = [
        ranked("1", 2, 2024),
        ranked("2", 1, 2019),
        ranked("3", None, 2026),
        ranked("4", 1, 2023),
        ranked("5", 2, None),
        ranked("6", 2, 2024),
    ]
    all_sentences = [s for p in papers for s in sentences(p.pmid)]
    build_store(store_path, **contents(papers=papers, sentences=all_sentences, chunks=[]))
    with ChunkStore(store_path) as store:
        assert store.pmids_by_tier() == ["4", "2", "6", "1", "5", "3"]


def test_count_papers_mentioning_searches_titles_and_sentences(store: ChunkStore) -> None:
    assert store.count_papers_mentioning(["title 1"]) == 1
    assert store.count_papers_mentioning(["FIRST sentence"]) == 2
    assert store.count_papers_mentioning(["glaucoma", "title 2"]) == 1
    assert store.count_papers_mentioning(["glaucoma"]) == 0
    assert store.count_papers_mentioning([]) == 0
