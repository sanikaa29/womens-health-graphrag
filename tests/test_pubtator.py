import json
import logging
from pathlib import Path
from typing import Any

import pytest
import requests

from ingestion.http_client import ClientError
from ingestion.pubtator import (
    MAX_PMIDS_PER_REQUEST,
    PUBTATOR_EXPORT_URL,
    PubTatorClient,
    PubTatorError,
    TransientPubTatorError,
)

EXPORT = json.dumps({"PubTator3": [{"id": "1", "passages": []}]}).encode()


class FakeResponse:
    def __init__(self, status_code: int, content: bytes) -> None:
        self.status_code = status_code
        self.content = content

    def json(self) -> Any:
        return json.loads(self.content)


class FakeSession:
    def __init__(self, *outcomes: FakeResponse | Exception) -> None:
        self.outcomes = list(outcomes)
        self.calls: list[dict[str, Any]] = []

    def get(self, url: str, **kwargs: Any) -> FakeResponse:
        self.calls.append({"url": url, **kwargs})
        outcome = self.outcomes.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome

    def close(self) -> None:
        pass


class FakeClock:
    def __init__(self) -> None:
        self.now = 0.0
        self.sleeps: list[float] = []

    def time(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.sleeps.append(seconds)
        self.now += seconds


def ok(content: bytes = EXPORT) -> FakeResponse:
    return FakeResponse(200, content)


def make_client(
    session: FakeSession, clock: FakeClock | None = None, **kwargs: Any
) -> PubTatorClient:
    clock = clock or FakeClock()
    return PubTatorClient(
        session=session,  # type: ignore[arg-type]
        clock=clock.time,
        sleep=clock.sleep,
        **kwargs,
    )


def test_export_gets_comma_separated_pmids() -> None:
    session = FakeSession(ok())

    content = make_client(session).export(["3", "1", "2"])

    assert content == EXPORT
    call = session.calls[0]
    assert call["url"] == PUBTATOR_EXPORT_URL
    assert call["params"] == {"pmids": "3,1,2"}
    assert call["timeout"] == 30


@pytest.mark.parametrize("size", [0, MAX_PMIDS_PER_REQUEST + 1])
def test_rejects_bad_batch_sizes(size: int) -> None:
    session = FakeSession()

    with pytest.raises(ValueError, match="1 to 100 PMIDs"):
        make_client(session).export([str(i) for i in range(size)])

    assert session.calls == []


def test_accepts_full_batch() -> None:
    session = FakeSession(ok())

    make_client(session).export([str(i) for i in range(MAX_PMIDS_PER_REQUEST)])

    assert len(session.calls[0]["params"]["pmids"].split(",")) == MAX_PMIDS_PER_REQUEST


def test_rate_limit_is_three_per_second() -> None:
    clock = FakeClock()
    session = FakeSession(ok(), ok(), ok())
    client = make_client(session, clock=clock)

    for pmid in ("1", "2", "3"):
        client.export([pmid])

    assert clock.sleeps == pytest.approx([1 / 3, 1 / 3])


@pytest.mark.parametrize(
    "failure",
    [
        FakeResponse(429, b"[]"),
        FakeResponse(503, b"<html>down</html>"),
        requests.Timeout("slow"),
        requests.ConnectionError("reset"),
    ],
)
def test_retries_transient_failures(failure: FakeResponse | Exception) -> None:
    session = FakeSession(failure, ok())

    assert make_client(session).export(["1"]) == EXPORT
    assert len(session.calls) == 2


def test_gives_up_after_max_attempts() -> None:
    session = FakeSession(*[FakeResponse(502, b"")] * 3)

    with pytest.raises(TransientPubTatorError, match="HTTP 502"):
        make_client(session, max_attempts=3).export(["1"])

    assert len(session.calls) == 3


def test_400_is_not_retried_and_explains_why() -> None:
    message = b'["The field \\"pmids\\" can not be longer than 100"]'
    session = FakeSession(FakeResponse(400, message), ok())

    with pytest.raises(PubTatorError, match='HTTP 400 \\(The field "pmids" can not be longer'):
        make_client(session).export(["1"])

    assert len(session.calls) == 1


def test_errors_are_client_errors_without_urls() -> None:
    session = FakeSession(*[requests.ConnectionError(f"{PUBTATOR_EXPORT_URL}?pmids=1")] * 2)

    with pytest.raises(ClientError) as info:
        make_client(session, max_attempts=2).export(["1"])

    assert PUBTATOR_EXPORT_URL not in str(info.value)
    assert info.value.__cause__ is None


def test_non_json_body_is_an_error_and_not_cached(tmp_path: Path) -> None:
    session = FakeSession(ok(b"<html>maintenance</html>"))

    with pytest.raises(PubTatorError, match="not JSON"):
        make_client(session, cache_dir=tmp_path).export(["1"])

    assert list(tmp_path.rglob("*.json")) == []


def test_retries_are_logged(caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.WARNING)
    session = FakeSession(FakeResponse(503, b""), ok())

    make_client(session).export(["1"])

    assert "biocjson: HTTP 503; retrying" in caplog.text


def test_caches_raw_batches(tmp_path: Path) -> None:
    session = FakeSession(ok())
    client = make_client(session, cache_dir=tmp_path)

    first = client.export(["1", "2"])
    second = client.export(["1", "2"])

    assert first == second == EXPORT
    assert len(session.calls) == 1
    (cached,) = tmp_path.rglob("*.json")
    assert cached.parent == tmp_path / "biocjson"
    assert cached.read_bytes() == EXPORT
    assert (client.downloads, client.cache_hits) == (1, 1)


def test_refresh_bypasses_cache(tmp_path: Path) -> None:
    make_client(FakeSession(ok(b"[]")), cache_dir=tmp_path).export(["1"])
    session = FakeSession(ok())

    assert make_client(session, cache_dir=tmp_path, refresh=True).export(["1"]) == EXPORT
    assert len(session.calls) == 1


def test_offline_uses_cache_only(tmp_path: Path) -> None:
    make_client(FakeSession(ok()), cache_dir=tmp_path).export(["1"])
    session = FakeSession()
    client = make_client(session, cache_dir=tmp_path, offline=True)

    assert client.export(["1"]) == EXPORT
    with pytest.raises(PubTatorError, match="not in the cache"):
        client.export(["2"])
    assert session.calls == []
