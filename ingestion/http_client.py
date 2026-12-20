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

DEFAULT_TIMEOUT_S = 30
DEFAULT_MAX_ATTEMPTS = 5

type Params = dict[str, str | int]


class ClientError(Exception):
    """A request failed. Messages never contain URLs or credentials."""


class TransientClientError(ClientError):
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


class CachedHttpClient:
    """Rate-limited HTTP client with retries and a raw-response cache.

    Subclasses implement _send for their service and set error_class and
    transient_error_class to their own exception types.
    """

    error_class: type[ClientError] = ClientError
    transient_error_class: type[TransientClientError] = TransientClientError

    def __init__(
        self,
        *,
        requests_per_second: float,
        cache_dir: Path | None = None,
        refresh: bool = False,
        offline: bool = False,
        session: requests.Session | None = None,
        timeout: float = DEFAULT_TIMEOUT_S,
        max_attempts: int = DEFAULT_MAX_ATTEMPTS,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self._cache_dir = cache_dir
        self._refresh = refresh
        self._offline = offline
        self.cache_hits = 0
        self.downloads = 0
        self._session = session or requests.Session()
        self._timeout = timeout
        self._limiter = RateLimiter(requests_per_second, clock=clock, sleep=sleep)
        self._retrying = Retrying(
            stop=stop_after_attempt(max_attempts),
            wait=wait_exponential(multiplier=1, min=1, max=30),
            retry=retry_if_exception_type(TransientClientError),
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

    def _send(self, endpoint: str, params: Params) -> bytes:
        raise NotImplementedError

    def _call[T](
        self,
        endpoint: str,
        params: Params,
        suffix: str,
        decode: Callable[[bytes], T],
    ) -> T:
        cache_path = self._cache_path(endpoint, params, suffix)
        if cache_path is not None and not self._refresh and cache_path.exists():
            self.cache_hits += 1
            return decode(cache_path.read_bytes())
        if self._offline:
            raise self.error_class(f"{endpoint}: response not in the cache and offline mode is on")

        content = self._retrying(self._send, endpoint, params)
        # Decoding first means error responses are never cached.
        decoded = decode(content)
        self.downloads += 1

        if cache_path is not None:
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            tmp_path = cache_path.with_suffix(".tmp")
            tmp_path.write_bytes(content)
            tmp_path.replace(cache_path)
        return decoded

    def _cache_path(self, endpoint: str, params: Params, suffix: str) -> Path | None:
        if self._cache_dir is None:
            return None
        # Only request parameters form the key; credentials are added later by _send.
        digest = hashlib.sha256(json.dumps(params, sort_keys=True).encode()).hexdigest()
        return self._cache_dir / endpoint / f"{digest}{suffix}"

    def _request(self, method: str, url: str, endpoint: str, **kwargs: Any) -> bytes:
        # Errors are raised "from None" so tracebacks never carry the underlying
        # request, whose URL or body may hold credentials.
        self._limiter.wait()
        try:
            response = getattr(self._session, method)(url, timeout=self._timeout, **kwargs)
        except requests.Timeout:
            raise self.transient_error_class(
                f"{endpoint}: no response within {self._timeout:g} s"
            ) from None
        except requests.ConnectionError:
            raise self.transient_error_class(f"{endpoint}: connection failed") from None
        except requests.RequestException as exc:
            raise self.error_class(f"{endpoint}: {type(exc).__name__}") from None

        status = response.status_code
        if status == 429 or status >= 500:
            raise self.transient_error_class(f"{endpoint}: HTTP {status}")
        if status >= 400:
            raise self.error_class(f"{endpoint}: HTTP {status}{self._error_detail(response)}")
        return response.content

    def _error_detail(self, response: requests.Response) -> str:
        try:
            error = response.json().get("error")
        except (ValueError, AttributeError):
            return ""
        return f" ({self._redact(str(error))})" if error else ""

    def _redact(self, text: str) -> str:
        return text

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
