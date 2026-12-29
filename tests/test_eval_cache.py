import hashlib
from pathlib import Path

from backend.evaluation.cache import AnswerKey, EvalCache, ScoreKey, file_hash, reference_digest
from backend.evaluation.run_eval import answer_key, generate
from tests.eval_fakes import question, response

SETTINGS = {
    "llm": "gemini",
    "prompt_versions": {"answer": "v1", "graph_answer": "v1"},
    "retriever_models": {"query_encoder": "qe@1", "reranker": "rr@1"},
    "graph_fingerprint": "fp1",
    "config_hashes": {"agent": "a1", "question_matching": "m1"},
}


def key(pipeline: str = "graph", **changes: object) -> AnswerKey:
    return answer_key(question(), pipeline, **(SETTINGS | changes))  # type: ignore[arg-type]


class CountingPipeline:
    def __init__(self) -> None:
        self.calls = 0

    def run(self, question: str, condition: str, top_n: int = 8) -> object:
        self.calls += 1
        return response()


def test_every_input_that_can_change_an_answer_changes_the_key() -> None:
    base = key().digest()

    assert key().digest() == base
    assert key(llm="other").digest() != base
    assert key(graph_fingerprint="fp2").digest() != base
    assert key(prompt_versions={"answer": "v1", "graph_answer": "v2"}).digest() != base
    assert key(config_hashes={"agent": "a2", "question_matching": "m1"}).digest() != base
    assert key(retriever_models={"query_encoder": "qe@2", "reranker": "rr@1"}).digest() != base
    assert key("agent").digest() != base
    assert answer_key(question(question="Other?"), "graph", **SETTINGS).digest() != base  # type: ignore[arg-type]


def test_the_vector_key_ignores_the_graph_and_the_agent_rules() -> None:
    base = key("vector").digest()

    assert key("vector", graph_fingerprint="fp2").digest() == base
    assert key("vector", config_hashes={"agent": "a2"}).digest() == base
    assert key("vector", prompt_versions={"answer": "v1", "graph_answer": "v9"}).digest() == base
    assert key("vector", prompt_versions={"answer": "v2", "graph_answer": "v1"}).digest() != base


def test_answers_and_scores_round_trip(tmp_path: Path) -> None:
    cache = EvalCache(tmp_path)
    answer = response()
    score_key = ScoreKey(answer=key().digest(), judge="j", embeddings="e", metrics_version="1")

    assert cache.get_answer(key()) is None
    cache.put_answer(key(), answer)
    cache.put_scores(score_key, {"faithfulness": 1.0})

    assert cache.get_answer(key()) == answer
    assert cache.get_scores(score_key) == {"faithfulness": 1.0}
    assert cache.get_scores(score_key.model_copy(update={"judge": "other"})) is None


def test_generation_calls_each_pipeline_once_and_then_reads_the_cache(tmp_path: Path) -> None:
    cache = EvalCache(tmp_path)
    pipeline = CountingPipeline()
    questions = [question("q01"), question("q02", question="Second?")]

    def keys(q, name):  # type: ignore[no-untyped-def]
        return answer_key(q, name, **SETTINGS)  # type: ignore[arg-type]

    first = generate(questions, {"vector": pipeline}, keys, cache)
    second = generate(questions, {"vector": pipeline}, keys, cache)

    assert pipeline.calls == 2
    assert [a[2] for a in first] == [a[2] for a in second]


def test_file_hash_follows_the_content(tmp_path: Path) -> None:
    path = tmp_path / "a.yaml"
    path.write_text("x: 1\n")
    first = file_hash(path)
    path.write_text("x: 2\n")

    assert file_hash(path) != first


def test_a_changed_reference_or_side_changes_the_score_key() -> None:
    def score_key(**fields: object) -> str:
        digest = reference_digest(question(**fields))
        return ScoreKey(
            answer="a", judge="j", embeddings="e", metrics_version="4", reference=digest
        ).digest()

    base = score_key()
    assert score_key(reference="Metformin helps [PMID:111]. It is unsafe [PMID:222].") != base
    assert score_key(type_="contested") != base
    assert score_key(note="edited note") == base


def test_score_keys_without_a_reference_hash_as_before() -> None:
    legacy = ScoreKey(answer="a", judge="j", embeddings="e", metrics_version="4")
    before = '{"answer":"a","judge":"j","embeddings":"e","metrics_version":"4"}'
    assert legacy.digest() == hashlib.sha256(before.encode()).hexdigest()[:24]
