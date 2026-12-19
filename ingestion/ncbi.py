import hashlib
import json
import logging
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any, Self

import requests
from tenacity import (
    RetryCallState,
    Retrying,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential,
)

logger = logging.getLogger(__name__)

EUTILS_BASE_URL = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils"
TOOL_NAME = "womens-health-graphrag"
MAX_ESEARCH_RESULTS = 9999
REQUESTS_PER_SECOND_WITH_KEY = 10
REQUESTS_PER_SECOND_WITHOUT_KEY = 3
DEFAULT_TIMEOUT_S = 30
DEFAULT_MAX_ATTEMPTS = 5


class NcbiError(Exception):
    """A request to E-utilities failed. Messages never contain URLs or credentials."""


class TransientNcbiError(NcbiError):
    """A failure worth retrying: HTTP 429, 5xx, a timeout or a dropped connection."""


class RateLimiter:
    def __init__(
        self,
        requests_per_second: float,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self.interval = 1.0 / requests_per_second
        self._clock = clock
        self._sleep = sleep
        self._next_allowed: float | None = None

    def wait(self) -> None:
        now = self._clock()
        if self._next_allowed is not None and now < self._next_allowed:
            self._sleep(self._next_allowed - now)
            now = self._next_allowed
        self._next_allowed = now + self.interval


class NcbiClient:
    def __init__(
        self,
        api_key: str | None,
        email: str,
        *,
        cache_dir: Path | None = None,
        refresh: bool = False,
        session: requests.Session | None = None,
        timeout: float = DEFAULT_TIMEOUT_S,
        max_attempts: int = DEFAULT_MAX_ATTEMPTS,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self._api_key = api_key
        self._email = email
        self._cache_dir = cache_dir
        self._refresh = refresh
        self._session = session or requests.Session()
        self._timeout = timeout
        rate = REQUESTS_PER_SECOND_WITH_KEY if api_key else REQUESTS_PER_SECOND_WITHOUT_KEY
        self._limiter = RateLimiter(rate, clock=clock, sleep=sleep)
        self._retrying = Retrying(
            stop=stop_after_attempt(max_attempts),
            wait=wait_exponential(multiplier=1, min=1, max=30),
            retry=retry_if_exception_type(TransientNcbiError),
            sleep=sleep,
            before_sleep=self._log_retry,
            reraise=True,
        )
        self._max_attempts = max_attempts

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def close(self) -> None:
        self._session.close()

    def esearch(
        self,
        term: str,
        retstart: int = 0,
        retmax: int = MAX_ESEARCH_RESULTS,
        sort: str | None = None,
    ) -> tuple[int, list[str]]:
        if retstart < 0 or retmax < 0 or retstart + retmax > MAX_ESEARCH_RESULTS:
            raise ValueError(
                f"retstart + retmax must stay within PubMed's {MAX_ESEARCH_RESULTS} result limit"
            )
        params: dict[str, str | int] = {
            "db": "pubmed",
            "term": term,
            "retstart": retstart,
            "retmax": retmax,
            "retmode": "json",
        }
        if sort:
            params["sort"] = sort

        result = self._call("esearch", params).get("esearchresult")
        if not isinstance(result, dict):
            raise NcbiError("esearch: response has no esearchresult")
        if "ERROR" in result:
            raise NcbiError(f"esearch rejected the query: {self._redact(str(result['ERROR']))}")
        return int(result["count"]), [str(pmid) for pmid in result.get("idlist", [])]

    def _call(self, endpoint: str, params: dict[str, str | int]) -> dict[str, Any]:
        cache_path = self._cache_path(endpoint, params)
        if cache_path is not None and not self._refresh and cache_path.exists():
            return json.loads(cache_path.read_text(encoding="utf-8"))

        payload = self._retrying(self._post, endpoint, params)

        if cache_path is not None:
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            tmp_path = cache_path.with_suffix(".tmp")
            tmp_path.write_text(json.dumps(payload), encoding="utf-8")
            tmp_path.replace(cache_path)
        return payload

    def _cache_path(self, endpoint: str, params: dict[str, str | int]) -> Path | None:
        if self._cache_dir is None:
            return None
        # Credentials are added after this point, so they never reach the cache key.
        digest = hashlib.sha256(json.dumps(params, sort_keys=True).encode()).hexdigest()
        return self._cache_dir / endpoint / f"{digest}.json"

    def _post(self, endpoint: str, params: dict[str, str | int]) -> dict[str, Any]:
        # POST keeps the API key in the request body, out of every URL. Errors are
        # raised "from None" so tracebacks never carry the underlying request.
        data: dict[str, str | int] = {**params, "tool": TOOL_NAME, "email": self._email}
        if self._api_key:
            data["api_key"] = self._api_key

        self._limiter.wait()
        try:
            response = self._session.post(
                f"{EUTILS_BASE_URL}/{endpoint}.fcgi", data=data, timeout=self._timeout
            )
        except requests.Timeout:
            raise TransientNcbiError(
                f"{endpoint}: no response within {self._timeout:g} s"
            ) from None
        except requests.ConnectionError:
            raise TransientNcbiError(f"{endpoint}: connection failed") from None
        except requests.RequestException as exc:
            raise NcbiError(f"{endpoint}: {type(exc).__name__}") from None

        status = response.status_code
        if status == 429 or status >= 500:
            raise TransientNcbiError(f"{endpoint}: HTTP {status}")
        if status >= 400:
            raise NcbiError(f"{endpoint}: HTTP {status}{self._error_detail(response)}")
        try:
            payload = response.json()
        except ValueError:
            raise NcbiError(f"{endpoint}: response is not JSON") from None
        if not isinstance(payload, dict):
            raise NcbiError(f"{endpoint}: unexpected response shape")
        return payload

    def _error_detail(self, response: requests.Response) -> str:
        try:
            error = response.json().get("error")
        except (ValueError, AttributeError):
            return ""
        return f" ({self._redact(str(error))})" if error else ""

    def _redact(self, text: str) -> str:
        return text.replace(self._api_key, "[redacted]") if self._api_key else text

    def _log_retry(self, state: RetryCallState) -> None:
        error = state.outcome.exception() if state.outcome else None
        delay = state.next_action.sleep if state.next_action else 0.0
        logger.warning(
            "%s; retrying in %.1f s (attempt %d of %d)",
            error,
            delay,
            state.attempt_number + 1,
            self._max_attempts,
        )
