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

    ollama_base_url: str = "http://localhost:11434"
    ollama_model: str = "qwen3:8b"

    google_api_key: SecretStr | None = None
    gemini_model: str | None = "gemini-3.5-flash-lite"

    answer_llm_provider: Literal["gemini", "ollama"] = "gemini"
    answer_prompt_version: str = "v1"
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
