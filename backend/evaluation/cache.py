import hashlib
import json
from pathlib import Path
from typing import Any

from pydantic import BaseModel

from backend.config import PROJECT_ROOT
from backend.evaluation.dataset import EvalQuestion
from backend.pipelines.schemas import QueryResponse

CACHE_DIR = PROJECT_ROOT / "data" / "cache" / "eval"


class AnswerKey(BaseModel):
    """Everything that can change a pipeline's answer to a question."""

    question: str
    condition: str
    top_n: int
    pipeline: str
    llm: str
    prompt_versions: dict[str, str]
    retriever_models: dict[str, str | None]
    graph_fingerprint: str | None
    config_hashes: dict[str, str]

    def digest(self) -> str:
        return hashlib.sha256(self.model_dump_json().encode()).hexdigest()[:24]


class ScoreKey(BaseModel):
    answer: str
    judge: str
    embeddings: str
    metrics_version: str
    # The question's reference answer and key papers, so that editing them scores again.
    reference: str | None = None

    def digest(self) -> str:
        # Keys from before the reference was added hash as they did then.
        return hashlib.sha256(self.model_dump_json(exclude_none=True).encode()).hexdigest()[:24]


def reference_digest(question: EvalQuestion) -> str:
    fields = question.model_dump(include={"reference", "key_pmids", "side_a_pmids", "side_b_pmids"})
    return hashlib.sha256(json.dumps(fields, sort_keys=True).encode()).hexdigest()[:16]


def file_hash(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()[:16]


class EvalCache:
    """Answers and scores on disk, one JSON file each, so scoring can be rerun without new
    answer calls and a report can be rebuilt without new judge calls."""

    def __init__(self, directory: Path = CACHE_DIR) -> None:
        self.answers = directory / "answers"
        self.scores = directory / "scores"

    def get_answer(self, key: AnswerKey) -> QueryResponse | None:
        data = self._read(self.answers / f"{key.digest()}.json")
        return QueryResponse.model_validate(data["response"]) if data else None

    def put_answer(self, key: AnswerKey, response: QueryResponse) -> None:
        self._write(
            self.answers / f"{key.digest()}.json",
            {"key": key.model_dump(), "response": response.model_dump(mode="json")},
        )

    def get_scores(self, key: ScoreKey) -> dict[str, Any] | None:
        data = self._read(self.scores / f"{key.digest()}.json")
        return data["scores"] if data else None

    def put_scores(self, key: ScoreKey, scores: dict[str, Any]) -> None:
        self._write(
            self.scores / f"{key.digest()}.json", {"key": key.model_dump(), "scores": scores}
        )

    @staticmethod
    def _read(path: Path) -> dict[str, Any] | None:
        return json.loads(path.read_text()) if path.exists() else None

    @staticmethod
    def _write(path: Path, data: dict[str, Any]) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(".tmp")
        temporary.write_text(json.dumps(data, indent=1))
        temporary.replace(path)
