from pathlib import Path

import pytest
from pydantic import ValidationError

from backend.config import (
    FEATURE_DEFAULTS,
    Condition,
    Settings,
    feature_flags,
    load_agent_config,
    load_concept_overrides,
    load_conditions,
    load_evidence_weights,
    load_grading_config,
    load_normalization_config,
    load_question_matching_config,
)

ENV_KEYS = (
    "NCBI_API_KEY",
    "NCBI_EMAIL",
    "PINECONE_API_KEY",
    "PINECONE_INDEX",
    "PINECONE_CONNECT_TIMEOUT",
    "PINECONE_READ_TIMEOUT",
    "ARTICLE_ENCODER_MODEL",
    "QUERY_ENCODER_MODEL",
    "EMBEDDING_DEVICE",
    "EMBEDDING_BATCH_SIZE",
    "RERANKER_MODEL",
    "RETRIEVAL_MIN_SCORE",
    "NEO4J_URI",
    "NEO4J_USER",
    "NEO4J_PASSWORD",
    "OLLAMA_BASE_URL",
    "OLLAMA_MODEL",
    "GOOGLE_API_KEY",
    "GEMINI_MODEL",
    "ANSWER_LLM_PROVIDER",
    "ANSWER_PROMPT_VERSION",
    "LLM_CONNECT_TIMEOUT",
    "LLM_READ_TIMEOUT",
    "LLM_INPUT_PRICE_PER_M",
    "LLM_OUTPUT_PRICE_PER_M",
    "EXTRACTION_LLM_PROVIDER",
    "EXTRACTION_PROMPT_VERSION",
    "EXTRACTION_LLM_READ_TIMEOUT",
    "CORS_ORIGINS",
    "LANGSMITH_API_KEY",
    "LANGSMITH_TRACING",
)


@pytest.fixture
def clean_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for key in ENV_KEYS:
        monkeypatch.delenv(key, raising=False)


def test_settings_load_from_env_file(tmp_path: Path, clean_env: None) -> None:
    env_file = tmp_path / ".env"
    env_file.write_text(
        "\n".join(
            [
                "NCBI_API_KEY=ncbi-test-key",
                "NCBI_EMAIL=test@example.com",
                "PINECONE_API_KEY=pinecone-test-key",
                "PINECONE_INDEX=test-index",
                "PINECONE_CONNECT_TIMEOUT=2.5",
                "PINECONE_READ_TIMEOUT=40",
                "ARTICLE_ENCODER_MODEL=test/article-encoder",
                "QUERY_ENCODER_MODEL=test/query-encoder",
                "EMBEDDING_DEVICE=cpu",
                "EMBEDDING_BATCH_SIZE=8",
                "RERANKER_MODEL=test/cross",
                "RETRIEVAL_MIN_SCORE=-1.5",
                "NEO4J_URI=bolt://neo4j.test:7687",
                "NEO4J_USER=tester",
                "NEO4J_PASSWORD=secret",
                "OLLAMA_BASE_URL=http://ollama.test:11434",
                "OLLAMA_MODEL=test-model",
                "GOOGLE_API_KEY=google-test-key",
                "GEMINI_MODEL=gemini-test",
                "EXTRACTION_LLM_PROVIDER=ollama",
                "EXTRACTION_PROMPT_VERSION=v1",
                "EXTRACTION_LLM_READ_TIMEOUT=600",
                "LANGSMITH_API_KEY=langsmith-test-key",
                "LANGSMITH_TRACING=true",
            ]
        ),
        encoding="utf-8",
    )

    settings = Settings(_env_file=env_file)

    assert (settings.pinecone_connect_timeout, settings.pinecone_read_timeout) == (2.5, 40.0)
    assert settings.ncbi_api_key is not None
    assert settings.ncbi_api_key.get_secret_value() == "ncbi-test-key"
    assert settings.ncbi_email == "test@example.com"
    assert settings.pinecone_index == "test-index"
    assert settings.article_encoder_model == "test/article-encoder"
    assert settings.query_encoder_model == "test/query-encoder"
    assert settings.embedding_device == "cpu"
    assert settings.embedding_batch_size == 8
    assert settings.reranker_model == "test/cross"
    assert settings.retrieval_min_score == -1.5
    assert settings.neo4j_uri == "bolt://neo4j.test:7687"
    assert settings.neo4j_user == "tester"
    assert settings.neo4j_password is not None
    assert settings.neo4j_password.get_secret_value() == "secret"
    assert settings.ollama_model == "test-model"
    assert settings.gemini_model == "gemini-test"
    assert settings.extraction_llm_provider == "ollama"
    assert settings.extraction_prompt_version == "v1"
    assert settings.extraction_llm_read_timeout == 600.0
    assert settings.langsmith_tracing is True


def test_settings_defaults_without_env_file(clean_env: None) -> None:
    settings = Settings(_env_file=None)

    assert settings.pinecone_index == "womens-health"
    assert (settings.pinecone_connect_timeout, settings.pinecone_read_timeout) == (5.0, 20.0)
    assert settings.article_encoder_model == "ncbi/MedCPT-Article-Encoder"
    assert settings.query_encoder_model == "ncbi/MedCPT-Query-Encoder"
    assert settings.embedding_device == "auto"
    assert settings.embedding_batch_size == 32
    assert settings.reranker_model == "ncbi/MedCPT-Cross-Encoder"
    assert settings.retrieval_min_score == 2.0
    assert settings.neo4j_uri == "bolt://localhost:7687"
    assert settings.ollama_model == "qwen3:8b"
    assert settings.gemini_model == "gemini-3.5-flash-lite"
    assert settings.extraction_llm_provider == "gemini"
    assert settings.extraction_prompt_version == "v2"
    assert settings.extraction_llm_read_timeout == 300.0
    assert settings.ncbi_api_key is None
    assert settings.langsmith_tracing is False


def test_empty_env_values_are_unset(tmp_path: Path, clean_env: None) -> None:
    env_file = tmp_path / ".env"
    env_file.write_text("PINECONE_API_KEY=\nPINECONE_INDEX=\nGEMINI_MODEL=\n", encoding="utf-8")

    settings = Settings(_env_file=env_file)

    assert settings.pinecone_api_key is None
    assert settings.pinecone_index == "womens-health"
    assert settings.gemini_model == "gemini-3.5-flash-lite"


def test_secrets_are_masked_in_repr(tmp_path: Path, clean_env: None) -> None:
    env_file = tmp_path / ".env"
    env_file.write_text("PINECONE_API_KEY=do-not-print\n", encoding="utf-8")

    assert "do-not-print" not in repr(Settings(_env_file=env_file))


def test_conditions_yaml() -> None:
    conditions = load_conditions()

    assert "pcos" in conditions
    pcos = conditions["pcos"]
    assert isinstance(pcos, Condition)
    assert pcos.name == "Polycystic ovary syndrome"
    assert pcos.mesh_id == "D011085"
    assert '"polycystic ovary syndrome"[MeSH]' in pcos.query
    assert isinstance(pcos.max_papers, int)
    assert pcos.max_papers == 3000


def test_evidence_weights_yaml() -> None:
    weights = load_evidence_weights()

    expected = {
        "Meta-Analysis",
        "Systematic Review",
        "Randomized Controlled Trial",
        "Observational Study",
        "Cohort Studies",
        "Case-Control Studies",
        "Review",
        "Case Reports",
        "default",
    }
    assert set(weights) == expected
    assert all(isinstance(value, float) for value in weights.values())
    assert all(0.0 <= value <= 1.0 for value in weights.values())
    assert weights["Meta-Analysis"] == 1.0
    assert weights["default"] == 0.3


def test_evidence_weights_require_default(tmp_path: Path) -> None:
    path = tmp_path / "weights.yaml"
    path.write_text("Review: 0.3\n", encoding="utf-8")

    with pytest.raises(ValueError, match="default"):
        load_evidence_weights(path)


@pytest.mark.parametrize("key", ["pinecone_connect_timeout", "pinecone_read_timeout"])
def test_pinecone_timeouts_must_be_positive(clean_env: None, key: str) -> None:
    with pytest.raises(ValidationError):
        Settings(_env_file=None, **{key: 0})


def test_answer_settings_from_env_file(tmp_path: Path, clean_env: None) -> None:
    env_file = tmp_path / ".env"
    env_file.write_text(
        "\n".join(
            [
                "ANSWER_LLM_PROVIDER=ollama",
                "ANSWER_PROMPT_VERSION=v2",
                "LLM_CONNECT_TIMEOUT=2",
                "LLM_READ_TIMEOUT=90",
                "LLM_INPUT_PRICE_PER_M=0.1",
                "LLM_OUTPUT_PRICE_PER_M=0.4",
                'CORS_ORIGINS=["http://localhost:5173","http://127.0.0.1:5173"]',
            ]
        ),
        encoding="utf-8",
    )

    settings = Settings(_env_file=env_file)

    assert settings.answer_llm_provider == "ollama"
    assert settings.answer_prompt_version == "v2"
    assert (settings.llm_connect_timeout, settings.llm_read_timeout) == (2.0, 90.0)
    assert (settings.llm_input_price_per_m, settings.llm_output_price_per_m) == (0.1, 0.4)
    assert settings.cors_origins == ["http://localhost:5173", "http://127.0.0.1:5173"]


def test_answer_settings_defaults(clean_env: None) -> None:
    settings = Settings(_env_file=None)

    assert settings.answer_llm_provider == "gemini"
    assert settings.answer_prompt_version == "v1"
    assert (settings.llm_connect_timeout, settings.llm_read_timeout) == (5.0, 60.0)
    assert (settings.llm_input_price_per_m, settings.llm_output_price_per_m) == (0.0, 0.0)
    assert settings.cors_origins == ["http://localhost:5173"]


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("answer_llm_provider", "openai"),
        ("llm_read_timeout", 0),
        ("llm_input_price_per_m", -1),
    ],
)
def test_answer_settings_are_validated(clean_env: None, key: str, value: object) -> None:
    with pytest.raises(ValidationError):
        Settings(_env_file=None, **{key: value})


def test_graph_rule_files_load() -> None:
    normalization = load_normalization_config()
    overrides = load_concept_overrides()
    grading = load_grading_config()

    assert 0 < normalization.abbreviation_threshold <= 1
    assert "placebo" in normalization.inactive_comparators
    assert overrides.merges[0].members == ["ent:Gene:3630"]
    assert grading.high.min_papers >= 2
    assert grading.mixed_share == 0.5
    assert "combination therapy" in normalization.generic_labels
    assert {m.canonical for m in overrides.merges} >= {"txt:ldl-c", "txt:hdl-c"}
    assert "smoking" in overrides.text_concepts
    clomiphene = next(m for m in overrides.merges if m.canonical == "ent:Chemical:MESH:D002996")
    assert clomiphene.members == ["txt:cc"]
    depression = next(m for m in overrides.merges if m.canonical == "ent:Disease:MESH:D003866")
    assert depression.members == ["txt:depression levels", "txt:depressive symptoms"]
    ovulation = next(m for m in overrides.merges if m.canonical == "txt:ovulation rate")
    assert ovulation.members == ["txt:cumulative ovulation rate"]


@pytest.mark.parametrize(
    "text",
    [
        "merges:\n  - {canonical: a, name: A, members: [b]}\nseparations: [[a, b]]\n",
        "merges:\n  - {canonical: a, name: A, members: [b]}\n"
        "  - {canonical: c, name: C, members: [b]}\n",
    ],
)
def test_contradictory_overrides_are_rejected(tmp_path: Path, text: str) -> None:
    path = tmp_path / "overrides.yaml"
    path.write_text(text, encoding="utf-8")

    with pytest.raises(ValueError):
        load_concept_overrides(path)


def test_agent_rules_load() -> None:
    config = load_agent_config()

    assert config.route.min_papers == 2
    assert config.route.conflicting_to_graph and config.route.comparison_to_graph
    assert config.plan.condition_labels["pcos"] == "PCOS"
    assert "research tool" in config.safety.response


def test_question_matching_rules_load() -> None:
    config = load_question_matching_config()

    assert {"effective", "rate", "outcome"} <= set(config.generic_words)
    assert {"to", "measured", "assessed", "used", "reported"} <= set(config.stopwords)
    assert config.min_text_name_length == 3


def test_invalid_agent_patterns_fail_at_load(tmp_path: Path) -> None:
    path = tmp_path / "agent.yaml"
    path.write_text(
        "safety: {patterns: ['(unclosed'], response: r}\n"
        "classify: {comparison: [], risk: [], fact: []}\n"
        "plan: {separators: [x], context_markers: [], option_endings: [], drop_words: []}\n"
        "route: {min_papers: 2}\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="invalid pattern"):
        load_agent_config(path)


def test_feature_flags_name_the_agent_v2_changes_and_none_for_v1() -> None:
    v2 = Settings(_env_file=None, neo4j_password="x")
    v1 = v2.model_copy(update=FEATURE_DEFAULTS)
    assert feature_flags(v2) == {
        "match_name_variants": True,
        "abstention_guard": True,
        "citation_verifier": "warn",
    }
    assert feature_flags(v1) == {}
