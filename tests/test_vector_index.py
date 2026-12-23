from typing import Any

import httpx
import pytest
from pinecone import ApiError, Metric, PineconeConnectionError, PineconeTimeoutError
from pydantic import SecretStr

from backend.config import Settings
from backend.retrieval.vector_index import (
    MAX_ATTEMPTS,
    UPSERT_BATCH_SIZE,
    Match,
    Vector,
    VectorIndex,
    VectorIndexError,
    clean_metadata,
    is_transient,
    pinecone_client,
)
from tests.fake_pinecone import FakePinecone

DIMENSION = 3


def make_index(client: FakePinecone, namespace: str = "pcos") -> VectorIndex:
    return VectorIndex(
        client, "womens-health", namespace, dimension=DIMENSION, sleep=lambda _: None
    )


def vector(i: int, values: list[float] | None = None, **metadata: object) -> Vector:
    return Vector(
        id=f"{i}:abstract:0",
        values=values or [float(i), 0.0, 1.0],
        metadata={"pmid": str(i), **metadata},
    )


def test_creates_missing_index_as_serverless_dotproduct() -> None:
    client = FakePinecone()

    assert make_index(client).ensure_index() is True

    [created] = client.created
    assert (created["name"], created["dimension"], created["metric"]) == (
        "womens-health",
        DIMENSION,
        "dotproduct",
    )
    assert (created["spec"].cloud, created["spec"].region) == ("aws", "us-east-1")


@pytest.mark.parametrize("metric", ["dotproduct", Metric.DOTPRODUCT])
def test_existing_index_with_the_right_shape_is_kept(metric: object) -> None:
    client = FakePinecone(existing={"womens-health": (DIMENSION, metric)})
    assert make_index(client).ensure_index() is False
    assert client.created == []


@pytest.mark.parametrize(
    ("existing", "message"),
    [
        ((384, "dotproduct"), "dimension 384 (expected 3)"),
        ((DIMENSION, "cosine"), "metric cosine (expected dotproduct)"),
        ((384, Metric.EUCLIDEAN), "dimension 384 (expected 3) and metric euclidean"),
    ],
)
def test_mismatched_index_stops_with_a_clear_error(
    existing: tuple[int, object], message: str
) -> None:
    client = FakePinecone(existing={"womens-health": existing})
    with pytest.raises(VectorIndexError, match=message.replace("(", r"\(").replace(")", r"\)")):
        make_index(client).ensure_index()
    assert client.created == []


def test_upsert_in_batches_of_100() -> None:
    client = FakePinecone(existing={"womens-health": (DIMENSION, "dotproduct")})
    index = make_index(client)

    assert index.upsert([vector(i) for i in range(250)]) == 250

    assert client.data.upserts == [UPSERT_BATCH_SIZE, UPSERT_BATCH_SIZE, 50]
    assert len(client.data.namespaces["pcos"]) == 250
    assert client.data.namespaces["pcos"]["7:abstract:0"] == {
        "id": "7:abstract:0",
        "values": [7.0, 0.0, 1.0],
        "metadata": {"pmid": "7"},
    }


@pytest.mark.parametrize(
    "error",
    [
        ApiError("rate limited", 429),
        ApiError("unavailable", 503),
        PineconeConnectionError("connection reset"),
        PineconeTimeoutError("timed out"),
    ],
)
def test_transient_errors_are_retried(error: Exception) -> None:
    client = FakePinecone(existing={"womens-health": (DIMENSION, "dotproduct")})
    client.data.failures["upsert"] = [error, error]

    make_index(client).upsert([vector(1)])

    assert client.data.upserts == [1]


def test_retries_are_counted() -> None:
    client = FakePinecone(existing={"womens-health": (DIMENSION, "dotproduct")})
    index = make_index(client)
    client.data.failures["upsert"] = [PineconeTimeoutError("timed out")] * 2

    index.upsert([vector(1)])
    index.upsert([vector(2)])

    assert index.retries == 2


def test_retries_give_up_after_max_attempts() -> None:
    client = FakePinecone(existing={"womens-health": (DIMENSION, "dotproduct")})
    client.data.failures["upsert"] = [ApiError("unavailable", 503)] * MAX_ATTEMPTS

    with pytest.raises(ApiError):
        make_index(client).upsert([vector(1)])
    assert client.data.upserts == []


def test_timeouts_end_in_a_clear_error_after_max_attempts() -> None:
    client = FakePinecone(existing={"womens-health": (DIMENSION, "dotproduct")})
    client.data.failures["query"] = [PineconeTimeoutError("The read operation timed out")] * (
        MAX_ATTEMPTS
    )

    with pytest.raises(VectorIndexError) as caught:
        make_index(client).query([1.0, 0.0, 0.0], top_k=1)

    message = str(caught.value)
    assert f"Pinecone query timed out {MAX_ATTEMPTS} times" in message
    assert "The read operation timed out" in message
    assert "PINECONE_CONNECT_TIMEOUT" in message
    assert "PINECONE_READ_TIMEOUT" in message
    assert isinstance(caught.value.__cause__, PineconeTimeoutError)


def test_a_timeout_that_recovers_is_retried() -> None:
    client = FakePinecone(existing={"womens-health": (DIMENSION, "dotproduct")})
    client.data.failures["query"] = [PineconeTimeoutError("timed out")]
    assert make_index(client).query([1.0, 0.0, 0.0], top_k=1) == []


def test_control_plane_timeouts_end_in_a_clear_error() -> None:
    client = FakePinecone()
    client.failures = [PineconeTimeoutError("timed out")] * MAX_ATTEMPTS
    with pytest.raises(VectorIndexError, match="Pinecone has_index timed out"):
        make_index(client).ensure_index()


def test_index_host_lookup_goes_through_retries() -> None:
    class FlakyClient(FakePinecone):
        def __init__(self) -> None:
            super().__init__(existing={"womens-health": (DIMENSION, "dotproduct")})
            self.lookups = 0

        def Index(self, *, name: str) -> Any:  # noqa: N802 - mirrors the Pinecone client
            self.lookups += 1
            if self.lookups == 1:
                raise PineconeTimeoutError("timed out")
            return super().Index(name=name)

    client = FlakyClient()
    assert make_index(client).count() == 0
    assert client.lookups == 2


def test_pinecone_client_sets_connect_and_read_timeouts(monkeypatch: pytest.MonkeyPatch) -> None:
    created: list[dict[str, Any]] = []
    monkeypatch.setattr("pinecone.Pinecone", lambda **kwargs: created.append(kwargs) or "client")
    settings = Settings(
        _env_file=None,
        pinecone_api_key=SecretStr("key"),
        pinecone_connect_timeout=3.0,
        pinecone_read_timeout=12.0,
    )

    assert pinecone_client(settings) == "client"

    [kwargs] = created
    assert kwargs["api_key"] == "key"
    assert kwargs["timeout"] == httpx.Timeout(12.0, connect=3.0)


def test_pinecone_client_needs_an_api_key() -> None:
    with pytest.raises(VectorIndexError, match="PINECONE_API_KEY"):
        pinecone_client(Settings(_env_file=None))


def test_client_errors_are_not_retried() -> None:
    client = FakePinecone(existing={"womens-health": (DIMENSION, "dotproduct")})
    client.data.failures["upsert"] = [ApiError("bad request", 400), ApiError("unused", 503)]

    with pytest.raises(ApiError, match="bad request"):
        make_index(client).upsert([vector(1)])
    assert len(client.data.failures["upsert"]) == 1


def test_control_plane_calls_are_retried() -> None:
    client = FakePinecone()
    client.failures = [ApiError("unavailable", 502)]
    assert make_index(client).ensure_index() is True


@pytest.mark.parametrize(
    ("error", "transient"),
    [
        (ApiError("x", 429), True),
        (ApiError("x", 500), True),
        (ApiError("x", 404), False),
        (ValueError("x"), False),
    ],
)
def test_is_transient(error: Exception, transient: bool) -> None:
    assert is_transient(error) is transient


def test_ids_follow_pagination() -> None:
    client = FakePinecone(existing={"womens-health": (DIMENSION, "dotproduct")})
    index = make_index(client)
    index.upsert([vector(i) for i in range(5)])

    assert index.ids() == {f"{i}:abstract:0" for i in range(5)}


def test_empty_namespace() -> None:
    client = FakePinecone(existing={"womens-health": (DIMENSION, "dotproduct")})
    index = make_index(client)
    assert index.ids() == set()
    assert index.count() == 0


def test_delete_and_count() -> None:
    client = FakePinecone(existing={"womens-health": (DIMENSION, "dotproduct")})
    index = make_index(client)
    index.upsert([vector(i) for i in range(4)])

    assert index.delete(["0:abstract:0", "3:abstract:0"]) == 2

    assert index.count() == 2
    assert index.ids() == {"1:abstract:0", "2:abstract:0"}


def test_namespaces_are_separate() -> None:
    client = FakePinecone(existing={"womens-health": (DIMENSION, "dotproduct")})
    make_index(client, "pcos").upsert([vector(1)])
    other = make_index(client, "endometriosis")
    assert other.ids() == set()
    assert other.count() == 0


def test_query_returns_scored_matches_with_metadata() -> None:
    client = FakePinecone(existing={"womens-health": (DIMENSION, "dotproduct")})
    index = make_index(client)
    index.upsert(
        [
            vector(1, [1.0, 0.0, 0.0], year=2020),
            vector(2, [3.0, 0.0, 0.0], year=2024),
            vector(3, [2.0, 0.0, 0.0], year=2024),
        ]
    )

    assert index.query([1.0, 0.0, 0.0], top_k=2) == [
        Match(chunk_id="2:abstract:0", score=3.0, metadata={"pmid": "2", "year": 2024}),
        Match(chunk_id="3:abstract:0", score=2.0, metadata={"pmid": "3", "year": 2024}),
    ]
    filtered = index.query([1.0, 0.0, 0.0], top_k=5, filter={"year": 2020})
    assert [match.chunk_id for match in filtered] == ["1:abstract:0"]


def test_clean_metadata_drops_nulls() -> None:
    assert clean_metadata({"pmid": "1", "year": None, "tier": None, "weight": 0.0}) == {
        "pmid": "1",
        "weight": 0.0,
    }


def test_ping_counts_vectors_in_one_request() -> None:
    client = FakePinecone(existing={"womens-health": (DIMENSION, "dotproduct")})
    index = make_index(client)
    index.upsert([vector(1), vector(2)])
    assert index.ping() == 2
    assert make_index(client, namespace="empty").ping() == 0


@pytest.mark.parametrize(
    ("error", "message"),
    [
        (PineconeTimeoutError("timed out"), "Pinecone did not respond in time"),
        (PineconeConnectionError("refused"), "Pinecone is unreachable"),
        (ApiError("unavailable", 503), "Pinecone is unreachable"),
    ],
)
def test_ping_does_not_retry(error: Exception, message: str) -> None:
    client = FakePinecone(existing={"womens-health": (DIMENSION, "dotproduct")})
    client.data.failures["stats"] = [error, error]

    with pytest.raises(VectorIndexError, match=message):
        make_index(client).ping()
    assert len(client.data.failures["stats"]) == 1
