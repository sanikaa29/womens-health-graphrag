import pytest
from pinecone import ApiError, Metric, PineconeConnectionError, PineconeTimeoutError

from backend.retrieval.vector_index import (
    MAX_ATTEMPTS,
    UPSERT_BATCH_SIZE,
    Match,
    Vector,
    VectorIndex,
    VectorIndexError,
    clean_metadata,
    is_transient,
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


def test_retries_give_up_after_max_attempts() -> None:
    client = FakePinecone(existing={"womens-health": (DIMENSION, "dotproduct")})
    client.data.failures["upsert"] = [ApiError("unavailable", 503)] * MAX_ATTEMPTS

    with pytest.raises(ApiError):
        make_index(client).upsert([vector(1)])
    assert client.data.upserts == []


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
