import json
import logging
from pathlib import Path
from typing import Any

import pytest
import requests

from ingestion.ncbi import (
    EUTILS_BASE_URL,
    TOOL_NAME,
    NcbiClient,
    NcbiError,
    RateLimiter,
    TransientNcbiError,
)

API_KEY = "ncbi-secret-key-123"
EMAIL = "test@example.com"


class FakeResponse:
    def __init__(self, status_code: int = 200, payload: Any = None) -> None:
        self.status_code = status_code
        self._payload = payload
        self.content = b"" if payload is None else json.dumps(payload).encode()

    def json(self) -> Any:
        if self._payload is None:
            raise ValueError("no JSON body")
        return self._payload


class FakeSession:
    """Plays back queued responses or exceptions, recording every POST."""

    def __init__(self, *outcomes: FakeResponse | Exception) -> None:
        self.outcomes = list(outcomes)
        self.calls: list[dict[str, Any]] = []
        self.closed = False

    def post(self, url: str, **kwargs: Any) -> FakeResponse:
        self.calls.append({"url": url, **kwargs})
        outcome = self.outcomes.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome

    def close(self) -> None:
        self.closed = True


class FakeClock:
    def __init__(self) -> None:
        self.now = 1000.0
        self.sleeps: list[float] = []

    def time(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.sleeps.append(seconds)
        self.now += seconds


def esearch_payload(count: int, pmids: list[str]) -> dict[str, Any]:
    return {"esearchresult": {"count": str(count), "idlist": pmids}}


def ok(count: int = 2, pmids: list[str] | None = None) -> FakeResponse:
    return FakeResponse(200, esearch_payload(count, pmids or ["111", "222"]))


def make_client(
    session: FakeSession,
    clock: FakeClock | None = None,
    api_key: str | None = API_KEY,
    **kwargs: Any,
) -> NcbiClient:
    clock = clock or FakeClock()
    return NcbiClient(
        api_key,
        EMAIL,
        session=session,  # type: ignore[arg-type]
        clock=clock.time,
        sleep=clock.sleep,
        **kwargs,
    )


def assert_safe(exc: BaseException) -> None:
    assert API_KEY not in str(exc)
    assert EUTILS_BASE_URL not in str(exc)
    assert exc.__cause__ is None
    assert exc.__suppress_context__ or exc.__context__ is None


def test_esearch_returns_count_and_pmids() -> None:
    session = FakeSession(ok(41, ["3", "2", "1"]))

    count, pmids = make_client(session).esearch("pcos", retstart=5, retmax=3, sort="pub_date")

    assert (count, pmids) == (41, ["3", "2", "1"])


def test_credentials_go_in_post_body_not_url() -> None:
    session = FakeSession(ok())

    make_client(session).esearch("pcos")

    call = session.calls[0]
    assert call["url"] == f"{EUTILS_BASE_URL}/esearch.fcgi"
    assert "?" not in call["url"]
    assert call["data"]["api_key"] == API_KEY
    assert call["data"]["email"] == EMAIL
    assert call["data"]["tool"] == TOOL_NAME
    assert call["data"]["term"] == "pcos"


def test_api_key_omitted_when_not_set() -> None:
    session = FakeSession(ok())

    make_client(session, api_key=None).esearch("pcos")

    assert "api_key" not in session.calls[0]["data"]


@pytest.mark.parametrize(("api_key", "interval"), [(API_KEY, 0.1), (None, 1 / 3)])
def test_rate_limit_spaces_requests(api_key: str | None, interval: float) -> None:
    clock = FakeClock()
    session = FakeSession(ok(), ok(), ok())
    client = make_client(session, clock=clock, api_key=api_key)

    for _ in range(3):
        client.esearch("pcos")

    assert clock.sleeps == pytest.approx([interval, interval])


def test_rate_limiter_does_not_sleep_after_idle_time() -> None:
    clock = FakeClock()
    limiter = RateLimiter(10, clock=clock.time, sleep=clock.sleep)

    limiter.wait()
    clock.now += 5
    limiter.wait()

    assert clock.sleeps == []


def test_retries_429_then_succeeds() -> None:
    clock = FakeClock()
    session = FakeSession(FakeResponse(429, {}), ok(7, ["9"]))

    count, pmids = make_client(session, clock=clock).esearch("pcos")

    assert (count, pmids) == (7, ["9"])
    assert len(session.calls) == 2
    assert any(s >= 1 for s in clock.sleeps)


@pytest.mark.parametrize(
    "failure",
    [
        FakeResponse(500, None),
        FakeResponse(503, {}),
        requests.Timeout(f"read timed out: {EUTILS_BASE_URL}/esearch.fcgi?api_key={API_KEY}"),
        requests.ConnectionError("connection reset"),
    ],
)
def test_retries_transient_failures(failure: FakeResponse | Exception) -> None:
    session = FakeSession(failure, ok())

    make_client(session).esearch("pcos")

    assert len(session.calls) == 2


def test_backoff_grows_exponentially() -> None:
    clock = FakeClock()
    session = FakeSession(*(FakeResponse(503, {}) for _ in range(3)), ok())

    make_client(session, clock=clock).esearch("pcos")

    backoffs = [s for s in clock.sleeps if s >= 1]
    assert backoffs == sorted(backoffs)
    assert backoffs[-1] > backoffs[0]


def test_gives_up_after_max_attempts() -> None:
    session = FakeSession(*(FakeResponse(503, {}) for _ in range(3)))

    with pytest.raises(TransientNcbiError, match="HTTP 503") as info:
        make_client(session, max_attempts=3).esearch("pcos")

    assert len(session.calls) == 3
    assert_safe(info.value)


def test_no_retry_on_400() -> None:
    session = FakeSession(FakeResponse(400, {"error": "API key invalid"}), ok())

    with pytest.raises(NcbiError, match="HTTP 400 \\(API key invalid\\)") as info:
        make_client(session).esearch("pcos")

    assert not isinstance(info.value, TransientNcbiError)
    assert len(session.calls) == 1


def test_query_error_in_response_is_not_retried() -> None:
    session = FakeSession(FakeResponse(200, {"esearchresult": {"ERROR": "Invalid query"}}))

    with pytest.raises(NcbiError, match="Invalid query"):
        make_client(session).esearch("pcos[")

    assert len(session.calls) == 1


@pytest.mark.parametrize(
    "failure",
    [
        FakeResponse(400, {"error": f"API key {API_KEY} invalid"}),
        FakeResponse(200, {"esearchresult": {"ERROR": f"bad term near {API_KEY}"}}),
        requests.Timeout(f"{EUTILS_BASE_URL}/esearch.fcgi?api_key={API_KEY}"),
        requests.ConnectionError(f"{EUTILS_BASE_URL}/esearch.fcgi?api_key={API_KEY}"),
        requests.TooManyRedirects(f"{EUTILS_BASE_URL}/esearch.fcgi?api_key={API_KEY}"),
    ],
)
def test_api_key_never_in_errors(failure: FakeResponse | Exception) -> None:
    session = FakeSession(*([failure] * 3))

    with pytest.raises(NcbiError) as info:
        make_client(session, max_attempts=3).esearch("pcos")

    assert_safe(info.value)


def test_api_key_never_in_logs(caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.DEBUG)
    timeout = requests.Timeout(f"{EUTILS_BASE_URL}/esearch.fcgi?api_key={API_KEY}")
    session = FakeSession(timeout, FakeResponse(429, {}), FakeResponse(502, None), ok())

    make_client(session).esearch("pcos")

    assert "retrying" in caplog.text
    assert API_KEY not in caplog.text
    assert EUTILS_BASE_URL not in caplog.text


@pytest.mark.parametrize(("retstart", "retmax"), [(0, 10_000), (9_000, 1_000), (-1, 5)])
def test_rejects_requests_beyond_result_limit(retstart: int, retmax: int) -> None:
    session = FakeSession()

    with pytest.raises(ValueError, match="9999"):
        make_client(session).esearch("pcos", retstart=retstart, retmax=retmax)

    assert session.calls == []


def test_cache_reuses_responses(tmp_path: Path) -> None:
    session = FakeSession(ok(5, ["1"]))
    client = make_client(session, cache_dir=tmp_path)

    first = client.esearch("pcos", retmax=1)
    second = client.esearch("pcos", retmax=1)

    assert first == second == (5, ["1"])
    assert len(session.calls) == 1
    files = list(tmp_path.rglob("*.json"))
    assert len(files) == 1
    assert files[0].parent.name == "esearch"
    assert API_KEY not in files[0].name
    assert API_KEY not in files[0].read_text()
    assert EMAIL not in files[0].read_text()


def test_cache_key_depends_on_parameters(tmp_path: Path) -> None:
    session = FakeSession(ok(), ok())
    client = make_client(session, cache_dir=tmp_path)

    client.esearch("pcos", retmax=1)
    client.esearch("pcos", retmax=2)

    assert len(session.calls) == 2
    assert len(list(tmp_path.rglob("*.json"))) == 2


def test_refresh_bypasses_and_overwrites_cache(tmp_path: Path) -> None:
    make_client(FakeSession(ok(1, ["old"])), cache_dir=tmp_path).esearch("pcos")
    session = FakeSession(ok(2, ["new"]))

    result = make_client(session, cache_dir=tmp_path, refresh=True).esearch("pcos")

    assert result == (2, ["new"])
    assert len(session.calls) == 1
    cached = json.loads(next(tmp_path.rglob("*.json")).read_text())
    assert cached["esearchresult"]["idlist"] == ["new"]


def test_failed_requests_are_not_cached(tmp_path: Path) -> None:
    session = FakeSession(FakeResponse(400, {}))

    with pytest.raises(NcbiError):
        make_client(session, cache_dir=tmp_path).esearch("pcos")

    assert list(tmp_path.rglob("*.json")) == []


def test_context_manager_closes_session() -> None:
    session = FakeSession()

    with make_client(session):
        pass

    assert session.closed
