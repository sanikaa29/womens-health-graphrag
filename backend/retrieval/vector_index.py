import logging
from collections.abc import Callable, Iterable, Mapping, Sequence
from typing import Any

import httpx
from pinecone import ApiError, PineconeConnectionError, PineconeTimeoutError, ServerlessSpec
from pydantic import BaseModel
from tenacity import (
    RetryCallState,
    Retrying,
    before_sleep_log,
    retry_if_exception,
    stop_after_attempt,
    wait_exponential,
)

from backend.config import Settings
from backend.retrieval.encoders import EMBEDDING_DIMENSION

logger = logging.getLogger(__name__)

METRIC = "dotproduct"
CLOUD = "aws"
REGION = "us-east-1"
UPSERT_BATCH_SIZE = 100
DELETE_BATCH_SIZE = 1000
MAX_ATTEMPTS = 5

type MetadataValue = str | int | float | bool | list[str]


class VectorIndexError(Exception):
    pass


class Vector(BaseModel):
    id: str
    values: list[float]
    metadata: dict[str, MetadataValue]


class Match(BaseModel):
    chunk_id: str
    score: float
    metadata: dict[str, Any]


def is_transient(error: BaseException) -> bool:
    if isinstance(error, PineconeConnectionError | PineconeTimeoutError):
        return True
    return isinstance(error, ApiError) and (error.status_code == 429 or error.status_code >= 500)


def pinecone_client(settings: Settings) -> Any:
    """A Pinecone client whose every request, control and data plane, has connect and read
    timeouts. The client retries a timed-out request itself before raising."""
    from pinecone import Pinecone

    if settings.pinecone_api_key is None:
        raise VectorIndexError("PINECONE_API_KEY is not set in .env")
    timeout = httpx.Timeout(
        settings.pinecone_read_timeout, connect=settings.pinecone_connect_timeout
    )
    return Pinecone(api_key=settings.pinecone_api_key.get_secret_value(), timeout=timeout)


def clean_metadata(metadata: Mapping[str, MetadataValue | None]) -> dict[str, MetadataValue]:
    """Pinecone rejects null metadata values, so missing fields are left out."""
    return {key: value for key, value in metadata.items() if value is not None}


def _metric_name(metric: Any) -> str:
    return str(getattr(metric, "value", metric)).lower()


class VectorIndex:
    """One Pinecone namespace of one serverless index."""

    def __init__(
        self,
        client: Any,
        index_name: str,
        namespace: str,
        *,
        dimension: int = EMBEDDING_DIMENSION,
        sleep: Callable[[float], None] | None = None,
    ) -> None:
        self._client = client
        self.index_name = index_name
        self.namespace = namespace
        self.dimension = dimension
        self._index: Any = None
        # Running count of retried requests, so a caller can report the retries of one call.
        self.retries = 0
        log_retry = before_sleep_log(logger, logging.WARNING)

        def before_sleep(state: RetryCallState) -> None:
            self.retries += 1
            log_retry(state)

        self._retrying = Retrying(
            retry=retry_if_exception(is_transient),
            stop=stop_after_attempt(MAX_ATTEMPTS),
            wait=wait_exponential(multiplier=1, max=30),
            before_sleep=before_sleep,
            reraise=True,
            **({"sleep": sleep} if sleep is not None else {}),
        )

    def _call(self, function: Callable[..., Any], /, **kwargs: Any) -> Any:
        try:
            return self._retrying(function, **kwargs)
        except PineconeTimeoutError as error:
            name = getattr(function, "__name__", "request")
            raise VectorIndexError(
                f"Pinecone {name} timed out {MAX_ATTEMPTS} times ({error}): check the network, "
                "or raise PINECONE_CONNECT_TIMEOUT or PINECONE_READ_TIMEOUT in .env"
            ) from error

    def ensure_index(self) -> bool:
        """Creates the index if it is missing and returns whether it was created; raises
        VectorIndexError if an existing index does not have the expected shape."""
        if not self._call(self._client.has_index, name=self.index_name):
            logger.info("creating Pinecone index %s", self.index_name)
            self._client.create_index(
                name=self.index_name,
                dimension=self.dimension,
                metric=METRIC,
                spec=ServerlessSpec(cloud=CLOUD, region=REGION),
            )
            return True
        description = self._call(self._client.describe_index, name=self.index_name)
        problems = []
        if description.dimension != self.dimension:
            problems.append(f"dimension {description.dimension} (expected {self.dimension})")
        if _metric_name(description.metric) != METRIC:
            problems.append(f"metric {_metric_name(description.metric)} (expected {METRIC})")
        if problems:
            raise VectorIndexError(
                f"Pinecone index {self.index_name} exists with {' and '.join(problems)}: "
                "use another PINECONE_INDEX or delete the index"
            )
        return False

    @property
    def index(self) -> Any:
        if self._index is None:
            self._index = self._call(self._client.Index, name=self.index_name)
        return self._index

    def upsert(self, vectors: Sequence[Vector]) -> int:
        for start in range(0, len(vectors), UPSERT_BATCH_SIZE):
            batch = vectors[start : start + UPSERT_BATCH_SIZE]
            self._call(
                self.index.upsert,
                vectors=[vector.model_dump() for vector in batch],
                namespace=self.namespace,
                show_progress=False,
            )
        return len(vectors)

    def delete(self, ids: Iterable[str]) -> int:
        ids = list(ids)
        for start in range(0, len(ids), DELETE_BATCH_SIZE):
            self._call(
                self.index.delete,
                ids=ids[start : start + DELETE_BATCH_SIZE],
                namespace=self.namespace,
            )
        return len(ids)

    def ids(self) -> set[str]:
        found: set[str] = set()
        token: str | None = None
        while True:
            page = self._call(
                self.index.list_paginated, namespace=self.namespace, pagination_token=token
            )
            found.update(item.id for item in page.vectors)
            token = page.pagination.next if page.pagination else None
            if not token:
                return found

    def count(self) -> int:
        stats = self._call(self.index.describe_index_stats)
        summary = stats.namespaces.get(self.namespace)
        return summary.vector_count if summary else 0

    def ping(self) -> int:
        """Returns the namespace's vector count after one attempt, for health checks that must
        answer quickly; the client's own retries still apply."""
        try:
            stats = self.index.describe_index_stats()
        except PineconeTimeoutError as error:
            raise VectorIndexError(f"Pinecone did not respond in time ({error})") from error
        except (ApiError, PineconeConnectionError) as error:
            raise VectorIndexError(f"Pinecone is unreachable ({error})") from error
        summary = stats.namespaces.get(self.namespace)
        return summary.vector_count if summary else 0

    def query(
        self,
        vector: Sequence[float],
        top_k: int,
        filter: Mapping[str, Any] | None = None,
    ) -> list[Match]:
        response = self._call(
            self.index.query,
            vector=list(vector),
            top_k=top_k,
            filter=filter,
            namespace=self.namespace,
            include_metadata=True,
        )
        return [
            Match(chunk_id=match.id, score=match.score, metadata=dict(match.metadata or {}))
            for match in response.matches
        ]
