import re
from functools import lru_cache
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CONFIG_DIR = PROJECT_ROOT / "config"
CONDITIONS_PATH = CONFIG_DIR / "conditions.yaml"
EVIDENCE_WEIGHTS_PATH = CONFIG_DIR / "evidence_weights.yaml"
NORMALIZATION_PATH = CONFIG_DIR / "concept_normalization.yaml"
OVERRIDES_PATH = CONFIG_DIR / "concept_overrides.yaml"
GRADING_PATH = CONFIG_DIR / "evidence_grading.yaml"
AGENT_PATH = CONFIG_DIR / "agent.yaml"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=PROJECT_ROOT / ".env",
        env_file_encoding="utf-8",
        env_ignore_empty=True,
        extra="ignore",
    )

    ncbi_api_key: SecretStr | None = None
    ncbi_email: str | None = None

    pinecone_api_key: SecretStr | None = None
    pinecone_index: str = "womens-health"
    pinecone_connect_timeout: float = Field(default=5.0, gt=0)
    pinecone_read_timeout: float = Field(default=20.0, gt=0)

    article_encoder_model: str = "ncbi/MedCPT-Article-Encoder"
    query_encoder_model: str = "ncbi/MedCPT-Query-Encoder"
    embedding_device: Literal["auto", "mps", "cpu"] = "auto"
    embedding_batch_size: int = Field(default=32, gt=0)
    reranker_model: str = "ncbi/MedCPT-Cross-Encoder"
    retrieval_min_score: float = 2.0

    neo4j_uri: str = "bolt://localhost:7687"
    neo4j_user: str = "neo4j"
    neo4j_password: SecretStr | None = None
    neo4j_connect_timeout: float = Field(default=5.0, gt=0)
    graph_query_timeout: float = Field(default=5.0, gt=0)

    ollama_base_url: str = "http://localhost:11434"
    ollama_model: str = "qwen3:8b"

    google_api_key: SecretStr | None = None
    gemini_model: str | None = "gemini-3.5-flash-lite"

    answer_llm_provider: Literal["gemini", "ollama"] = "gemini"
    answer_prompt_version: str = "v1"
    graph_answer_prompt_version: str = "v1"
    llm_connect_timeout: float = Field(default=5.0, gt=0)
    llm_read_timeout: float = Field(default=60.0, gt=0)
    llm_input_price_per_m: float = Field(default=0.0, ge=0)
    llm_output_price_per_m: float = Field(default=0.0, ge=0)

    extraction_llm_provider: Literal["gemini", "ollama"] = "gemini"
    extraction_prompt_version: str = "v2"
    # Claim extraction replies are longer than answers, so a local model needs more time.
    extraction_llm_read_timeout: float = Field(default=300.0, gt=0)

    cors_origins: list[str] = Field(default_factory=lambda: ["http://localhost:5173"])

    langsmith_api_key: SecretStr | None = None
    langsmith_tracing: bool = False


@lru_cache
def get_settings() -> Settings:
    return Settings()


class Condition(BaseModel):
    name: str
    mesh_id: str
    query: str
    max_papers: int = Field(gt=0)


def _read_yaml(path: Path) -> dict[str, Any]:
    with path.open(encoding="utf-8") as f:
        data = yaml.safe_load(f)
    if not isinstance(data, dict):
        raise ValueError(f"{path} must contain a mapping at the top level")
    return data


def load_conditions(path: Path = CONDITIONS_PATH) -> dict[str, Condition]:
    return {key: Condition.model_validate(value) for key, value in _read_yaml(path).items()}


def load_evidence_weights(path: Path = EVIDENCE_WEIGHTS_PATH) -> dict[str, float]:
    weights = {str(key): float(value) for key, value in _read_yaml(path).items()}
    if "default" not in weights:
        raise ValueError(f"{path} must define a 'default' weight")
    return weights


class NormalizationConfig(BaseModel):
    abbreviation_threshold: float = Field(gt=0, le=1)
    filler_words: list[str]
    inactive_comparators: list[str]
    inactive_prefixes: list[str]
    comparator_qualifiers: list[str]
    generic_labels: list[str] = Field(default_factory=list)


class OverrideMerge(BaseModel):
    canonical: str
    name: str
    members: list[str] = Field(min_length=1)


class ConceptOverrides(BaseModel):
    merges: list[OverrideMerge] = Field(default_factory=list)
    separations: list[tuple[str, str]] = Field(default_factory=list)
    text_concepts: list[str] = Field(default_factory=list)


class GradeThreshold(BaseModel):
    min_weight: float = Field(ge=0)
    min_papers: int = Field(default=1, ge=1)


class GradingConfig(BaseModel):
    significance_bonus: float = Field(ge=0)
    agreement_threshold: float = Field(gt=0, le=1)
    mixed_share: float = Field(ge=0, le=1)
    high: GradeThreshold
    moderate: GradeThreshold


class SafetyRules(BaseModel):
    patterns: list[str] = Field(min_length=1)
    response: str = Field(min_length=1)


class ClassifyRules(BaseModel):
    comparison: list[str]
    risk: list[str]
    fact: list[str]


class PlanRules(BaseModel):
    separators: list[str] = Field(min_length=1)
    context_markers: list[str]
    option_endings: list[str]
    drop_words: list[str]
    condition_labels: dict[str, str] = Field(default_factory=dict)


class RouteRules(BaseModel):
    min_papers: int = Field(ge=1)
    conflicting_to_graph: bool = True
    comparison_to_graph: bool = True


class ConceptRules(BaseModel):
    generic_words: list[str] = Field(default_factory=list)


class AgentConfig(BaseModel):
    safety: SafetyRules
    classify: ClassifyRules
    plan: PlanRules
    route: RouteRules
    concepts: ConceptRules = Field(default_factory=ConceptRules)


def load_agent_config(path: Path = AGENT_PATH) -> AgentConfig:
    """Patterns are compiled here, so a broken one fails at startup rather than on a question."""
    config = AgentConfig.model_validate(_read_yaml(path))
    rules = config.classify
    patterns = [*config.safety.patterns, *rules.comparison, *rules.risk, *rules.fact]
    for pattern in [*patterns, *config.plan.separators]:
        try:
            re.compile(pattern)
        except re.error as error:
            raise ValueError(f"{path}: invalid pattern {pattern!r}: {error}") from None
    return config


def load_normalization_config(path: Path = NORMALIZATION_PATH) -> NormalizationConfig:
    return NormalizationConfig.model_validate(_read_yaml(path))


def load_concept_overrides(path: Path = OVERRIDES_PATH) -> ConceptOverrides:
    """Overrides that merge and separate the same pair contradict each other, so they are
    rejected instead of one silently winning."""
    overrides = ConceptOverrides.model_validate(_read_yaml(path))
    groups = [{merge.canonical, *merge.members} for merge in overrides.merges]
    for first, second in overrides.separations:
        if any(first in group and second in group for group in groups):
            raise ValueError(f"{path}: {first} and {second} are both merged and separated")
    seen: set[str] = set()
    for group in groups:
        if seen & group:
            raise ValueError(f"{path}: {sorted(seen & group)} appear in more than one merge")
        seen |= group
    return overrides


def load_grading_config(path: Path = GRADING_PATH) -> GradingConfig:
    return GradingConfig.model_validate(_read_yaml(path))
