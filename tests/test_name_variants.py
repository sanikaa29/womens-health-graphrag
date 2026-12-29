from pathlib import Path

from backend.config import QuestionMatchingConfig, Settings
from backend.graph.queries import ConceptName, MatchRules, match_concepts, with_aliases
from backend.pipelines.graph_rag import alias_loader, build_graph_pipeline
from backend.retrieval.chunk_store import ChunkStore, build_store
from backend.retrieval.records import StoredEntity
from tests.test_chunk_store import contents

PE = ConceptName(key="ent:Disease:MESH:D011225", name="Pre-Eclampsia")
SA = ConceptName(key="ent:Disease:MESH:D000022", name="Abortion Spontaneous")
VARIANTS = MatchRules(name_variants=True)


def names(question: str, concepts: list[ConceptName], rules: MatchRules) -> set[str]:
    return {m.name for m in match_concepts(question, concepts, frozenset(), None, rules)}


def test_hyphenated_names_match_their_joined_form_only_with_the_flag() -> None:
    assert names("Does PCOS raise the risk of preeclampsia?", [PE], VARIANTS) == {"Pre-Eclampsia"}
    assert names("Does PCOS raise the risk of preeclampsia?", [PE], MatchRules()) == set()
    joined = ConceptName(key="txt:x", name="preeclampsia")
    assert names("Is pre-eclampsia more common?", [joined], VARIANTS) == {"preeclampsia"}


def test_aliases_are_added_by_key_and_by_name_without_repeats() -> None:
    extended = with_aliases(
        [PE, SA],
        {SA.key: ["miscarriage", "Abortion Spontaneous"]},
        {"pre-eclampsia": ["preeclampsia"], "abortion spontaneous": ["miscarry", "miscarriage"]},
    )
    assert extended[0].aliases == ["preeclampsia"]
    assert extended[1].aliases == ["miscarriage", "miscarry"]
    assert names("Are women with PCOS more likely to miscarry?", extended, VARIANTS) == {
        "Abortion Spontaneous"
    }


def entity(pmid: str, identifier: str, mentions: list[str], kind: str = "Disease") -> StoredEntity:
    return StoredEntity(
        pmid=pmid,
        identifier=identifier,
        type=kind,
        name=mentions[0],
        concept_name=None,
        mentions=mentions,
        count=1,
        in_title=False,
    )


def mention_store(tmp_path: Path) -> ChunkStore:
    from tests.test_chunk_store import paper, sentences

    papers = [paper(str(n)) for n in range(1, 4)]
    entities = [
        entity("1", "MESH:D000022", ["miscarriage", "SAB", "pregnancy loss"]),
        *(entity(str(n), "MESH:D000022", ["miscarriage", "SAB"]) for n in range(2, 4)),
        *(entity(str(n), "MESH:D1", ["shared term"]) for n in range(1, 4)),
        *(entity(str(n), "MESH:D2", ["shared term"]) for n in range(1, 4)),
        *(entity(str(n), "9606", ["women"], "Species") for n in range(1, 4)),
    ]
    path = tmp_path / "store.sqlite"
    sentence_rows = [s for n in range(1, 4) for s in sentences(str(n))]
    build_store(
        path,
        **contents(
            papers=papers, sentences=sentence_rows, chunks=[], entities=entities, relations=[]
        ),
    )
    return ChunkStore(path)


def test_mentions_need_length_papers_one_entity_and_a_listed_type(tmp_path: Path) -> None:
    store = mention_store(tmp_path)
    names_by_entity = store.mention_names(types=["Disease"], min_papers=3, min_length=4)
    assert names_by_entity == {("Disease", "MESH:D000022"): ["miscarriage"]}
    assert store.mention_names(types=[], min_papers=1, min_length=1) == {}
    store.close()


def test_the_alias_loader_combines_mentions_and_synonyms(tmp_path: Path) -> None:
    store = mention_store(tmp_path)
    config = QuestionMatchingConfig(synonyms={"Abortion Spontaneous": ["miscarry"]})
    config.mention_aliases.types = ["Disease"]
    loaded = alias_loader(config, lambda condition: store)("pcos", [SA])
    assert loaded[0].aliases == ["miscarriage", "miscarry"]
    store.close()


def test_without_the_flag_the_graph_pipeline_adds_no_aliases() -> None:
    class Retriever:
        def chunk_store(self, condition: str) -> None:
            return None

    class Vector:
        retriever = Retriever()
        llm = None
        model_lock = None

    pipeline = build_graph_pipeline(
        Settings(_env_file=None, neo4j_password="x", match_name_variants=False), Vector()
    )
    assert pipeline.aliases is None and not pipeline.matching.name_variants
    flagged = build_graph_pipeline(Settings(_env_file=None, neo4j_password="x"), Vector())
    assert flagged.aliases is not None and flagged.matching.name_variants
