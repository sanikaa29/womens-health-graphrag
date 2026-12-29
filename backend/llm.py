import logging
import re
import threading
import time
from collections.abc import Callable
from typing import Any, Literal, Protocol

import requests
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

logger = logging.getLogger(__name__)

GEMINI_API_URL = "https://generativelanguage.googleapis.com/v1beta/models"
MAX_OUTPUT_TOKENS = 1024
MAX_ATTEMPTS = 3
TRANSIENT_STATUS_CODES = frozenset({429, 500, 502, 503, 504})
# Gemini 3 models cannot switch thinking off; "minimal" is the lowest level they accept.
GEMINI_THINKING_LEVEL = "minimal"
TRUNCATED_FINISH_REASONS = frozenset({"MAX_TOKENS", "length"})
ERROR_MESSAGE_MAX_CHARS = 200
QUOTA_STATUS = 429
# The longest wait for a per-minute limit inside one call; longer waits are left to the caller.
MAX_RATE_LIMIT_WAIT = 60.0
_RETRY_INFO = "type.googleapis.com/google.rpc.RetryInfo"
_QUOTA_FAILURE = "type.googleapis.com/google.rpc.QuotaFailure"


class LLMError(Exception):
    """An LLM request failed; the message is safe to show to API clients."""

    def __init__(self, message: str, *, status_code: int | None = None) -> None:
        super().__init__(message)
        self.status_code = status_code


class TransientLLMError(LLMError):
    pass


class RateLimitError(TransientLLMError):
    """A per-minute limit: the request can succeed after retry_after seconds."""

    def __init__(self, message: str, *, retry_after: float | None, quota_ids: list[str]) -> None:
        super().__init__(message, status_code=QUOTA_STATUS)
        self.retry_after = retry_after
        self.quota_ids = quota_ids


class DailyQuotaError(LLMError):
    """A daily quota is used up; retrying fails until it resets."""

    def __init__(self, message: str, *, quota_ids: list[str]) -> None:
        super().__init__(message, status_code=QUOTA_STATUS)
        self.quota_ids = quota_ids


class RateLimiter:
    """Spaces calls evenly so no more than requests_per_minute start in any minute. Each call
    reserves the next free slot under a lock, so threads sharing a limiter wait their turn."""

    def __init__(
        self,
        requests_per_minute: float,
        *,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self.interval = 60.0 / requests_per_minute
        self._clock = clock
        self._sleep = sleep
        self._next: float | None = None
        self._lock = threading.Lock()

    def wait(self) -> float:
        with self._lock:
            now = self._clock()
            start = now if self._next is None else max(now, self._next)
            self._next = start + self.interval
        delay = start - now
        if delay > 0:
            self._sleep(delay)
        return delay


_shared_limiters: dict[str, RateLimiter] = {}
_shared_lock = threading.Lock()


def shared_limiter(model: str, requests_per_minute: float) -> RateLimiter:
    """One limiter per model in a process, since the provider counts requests per model."""
    with _shared_lock:
        if model not in _shared_limiters:
            _shared_limiters[model] = RateLimiter(requests_per_minute)
        return _shared_limiters[model]


def quota_error(message: str, body: Any) -> LLMError:
    """Classifies a Gemini 429 by the quota it names: a per-minute limit is retried after the
    delay Gemini asks for, a daily quota is not; one without quota details stays transient."""
    error = body.get("error") if isinstance(body, dict) else None
    details = error.get("details") if isinstance(error, dict) else None
    details = details if isinstance(details, list) else []
    quota_ids: list[str] = []
    retry_after = None
    for detail in details:
        if not isinstance(detail, dict):
            continue
        if detail.get("@type") == _QUOTA_FAILURE:
            quota_ids += [str(v.get("quotaId", "")) for v in detail.get("violations") or [] if v]
        elif detail.get("@type") == _RETRY_INFO:
            match = re.fullmatch(r"(\d+(?:\.\d+)?)s", str(detail.get("retryDelay", "")))
            retry_after = float(match.group(1)) if match else None
    if any("PerDay" in quota_id for quota_id in quota_ids):
        return DailyQuotaError(message, quota_ids=quota_ids)
    if quota_ids or retry_after is not None:
        return RateLimitError(message, retry_after=retry_after, quota_ids=quota_ids)
    return TransientLLMError(message, status_code=QUOTA_STATUS)


def _retry_wait(fallback: Callable[[RetryCallState], float]) -> Callable[[RetryCallState], float]:
    def wait(state: RetryCallState) -> float:
        error = state.outcome.exception() if state.outcome else None
        if isinstance(error, RateLimitError) and error.retry_after is not None:
            return min(error.retry_after, MAX_RATE_LIMIT_WAIT)
        return fallback(state)

    return wait


class LLMResult(BaseModel):
    text: str
    input_tokens: int
    output_tokens: int
    model: str
    latency_ms: float
    finish_reason: str | None
    cost_usd: float

    @property
    def truncated(self) -> bool:
        return self.finish_reason in TRUNCATED_FINISH_REASONS


class Session(Protocol):
    def post(self, url: str, **kwargs: Any) -> requests.Response: ...


Provider = Literal["gemini", "ollama"]


class LLMClient:
    """Answers a system and user prompt with Gemini or a local Ollama model, at temperature 0.

    The provider defaults to ANSWER_LLM_PROVIDER."""

    def __init__(
        self,
        settings: Settings,
        *,
        provider: Provider | None = None,
        session: Session | None = None,
        sleep: Callable[[float], None] | None = None,
        clock: Callable[[], float] = time.perf_counter,
        limiter: RateLimiter | None = None,
    ) -> None:
        self.provider = provider or settings.answer_llm_provider
        if self.provider == "gemini":
            if settings.google_api_key is None:
                raise LLMError("GOOGLE_API_KEY is not set in .env")
            if not settings.gemini_model:
                raise LLMError("GEMINI_MODEL is not set in .env")
            self.model = settings.gemini_model
            self._limiter: RateLimiter | None = limiter or shared_limiter(
                self.model, settings.gemini_requests_per_minute
            )
        else:
            self._limiter = limiter
            self.model = settings.ollama_model
        self._api_key = settings.google_api_key
        self._ollama_url = settings.ollama_base_url.rstrip("/")
        self._num_ctx = settings.ollama_num_ctx
        self._timeout = (settings.llm_connect_timeout, settings.llm_read_timeout)
        self._prices = (settings.llm_input_price_per_m, settings.llm_output_price_per_m)
        self._session = session or requests.Session()
        self._clock = clock
        self._retrying = Retrying(
            retry=retry_if_exception(lambda error: isinstance(error, TransientLLMError)),
            stop=stop_after_attempt(MAX_ATTEMPTS),
            wait=_retry_wait(wait_exponential(multiplier=1, max=10)),
            before_sleep=before_sleep_log(logger, logging.WARNING),
            reraise=True,
            **({"sleep": sleep} if sleep is not None else {}),
        )
        self._call = self._request
        if settings.langsmith_tracing and self.provider == "gemini":
            self._call = _traced(self._request, self.model)

    def generate(
        self,
        system: str,
        prompt: str,
        *,
        json_schema: dict[str, Any] | None = None,
        max_output_tokens: int = MAX_OUTPUT_TOKENS,
    ) -> LLMResult:
        """With json_schema, the provider is asked for JSON that follows the schema."""
        return self._call(system, prompt, json_schema, max_output_tokens)

    def _request(
        self,
        system: str,
        prompt: str,
        json_schema: dict[str, Any] | None,
        max_output_tokens: int,
    ) -> LLMResult:
        started = self._clock()
        request = self._gemini if self.provider == "gemini" else self._ollama
        text, input_tokens, output_tokens, finish_reason = self._retrying(
            request, system, prompt, json_schema, max_output_tokens
        )
        input_price, output_price = self._prices
        return LLMResult(
            text=text,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            model=self.model,
            latency_ms=(self._clock() - started) * 1000,
            finish_reason=finish_reason,
            cost_usd=(input_tokens * input_price + output_tokens * output_price) / 1_000_000,
        )

    def _redact(self, text: str) -> str:
        if self._api_key is not None:
            text = text.replace(self._api_key.get_secret_value(), "[redacted]")
        text = " ".join(text.split())
        if len(text) > ERROR_MESSAGE_MAX_CHARS:
            text = text[: ERROR_MESSAGE_MAX_CHARS - 3].rstrip() + "..."
        return text

    def _post(self, url: str, name: str, **kwargs: Any) -> dict[str, Any]:
        try:
            response = self._session.post(url, timeout=self._timeout, **kwargs)
        except requests.Timeout as error:
            raise TransientLLMError(f"{name} did not respond in time") from error
        except requests.ConnectionError as error:
            raise TransientLLMError(f"cannot connect to {name}") from error
        if response.status_code != 200:
            detail = self._redact(_error_detail(response))
            message = f"{name} returned HTTP {response.status_code}"
            message = f"{message}: {detail}" if detail else message
            if response.status_code == QUOTA_STATUS:
                raise quota_error(message, _json_or_none(response))
            if response.status_code in TRANSIENT_STATUS_CODES:
                raise TransientLLMError(message, status_code=response.status_code)
            raise LLMError(message, status_code=response.status_code)
        try:
            return response.json()
        except ValueError as error:
            raise LLMError(f"{name} returned a response that is not JSON") from error

    def _gemini(
        self,
        system: str,
        prompt: str,
        json_schema: dict[str, Any] | None,
        max_output_tokens: int,
    ) -> tuple[str, int, int, str | None]:
        config: dict[str, Any] = {
            "temperature": 0,
            "maxOutputTokens": max_output_tokens,
            "thinkingConfig": {"thinkingLevel": GEMINI_THINKING_LEVEL},
        }
        if json_schema is not None:
            config["responseMimeType"] = "application/json"
            config["responseJsonSchema"] = json_schema
        body = {
            "systemInstruction": {"parts": [{"text": system}]},
            "contents": [{"role": "user", "parts": [{"text": prompt}]}],
            "generationConfig": config,
        }
        if self._limiter is not None:
            self._limiter.wait()
        data = self._post(
            f"{GEMINI_API_URL}/{self.model}:generateContent",
            "Gemini",
            headers={"x-goog-api-key": self._api_key.get_secret_value()},
            json=body,
        )
        candidates = data.get("candidates") or []
        if not candidates:
            reason = (data.get("promptFeedback") or {}).get("blockReason", "unknown")
            raise LLMError(f"Gemini returned no answer (blocked: {reason})")
        candidate = candidates[0]
        finish_reason = candidate.get("finishReason")
        parts = (candidate.get("content") or {}).get("parts") or []
        # Parts flagged as thought hold reasoning, not the answer.
        text = "".join(part.get("text", "") for part in parts if not part.get("thought"))
        if not text.strip():
            raise LLMError(f"Gemini returned an empty answer (finish reason {finish_reason})")
        usage = data.get("usageMetadata") or {}
        # Thinking tokens are billed as output tokens.
        output_tokens = usage.get("candidatesTokenCount", 0) + usage.get("thoughtsTokenCount", 0)
        return text.strip(), usage.get("promptTokenCount", 0), output_tokens, finish_reason

    def _ollama(
        self,
        system: str,
        prompt: str,
        json_schema: dict[str, Any] | None,
        max_output_tokens: int,
    ) -> tuple[str, int, int, str | None]:
        body: dict[str, Any] = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": prompt},
            ],
            "stream": False,
            "think": False,
            "options": {"temperature": 0, "num_predict": max_output_tokens},
        }
        if self._num_ctx is not None:
            # Ollama silently drops the start of a prompt longer than its context window.
            body["options"]["num_ctx"] = self._num_ctx
        if json_schema is not None:
            body["format"] = json_schema
        data = self._post(f"{self._ollama_url}/api/chat", "Ollama", json=body)
        text = (data.get("message") or {}).get("content", "")
        if not text.strip():
            raise LLMError("Ollama returned an empty answer")
        return (
            text.strip(),
            data.get("prompt_eval_count", 0),
            data.get("eval_count", 0),
            data.get("done_reason"),
        )


def _trace_inputs(inputs: dict[str, Any]) -> dict[str, Any]:
    # Only the prompt is recorded; the client and its key never are.
    return {
        "messages": [
            {"role": "system", "content": inputs.get("system", "")},
            {"role": "user", "content": inputs.get("prompt", "")},
        ],
        "json_output": inputs.get("json_schema") is not None,
        "max_output_tokens": inputs.get("max_output_tokens"),
    }


def _trace_outputs(result: LLMResult) -> dict[str, Any]:
    return {
        "output": result.text,
        "finish_reason": result.finish_reason,
        "usage_metadata": {
            "input_tokens": result.input_tokens,
            "output_tokens": result.output_tokens,
            "total_tokens": result.input_tokens + result.output_tokens,
        },
    }


def _traced(
    request: Callable[[str, str, dict[str, Any] | None, int], LLMResult], model: str
) -> Callable[[str, str, dict[str, Any] | None, int], LLMResult]:
    """The Gemini call as a LangSmith LLM run, recorded only when tracing is on in the
    current context, as it is inside a traced query."""
    from langsmith import traceable

    return traceable(
        run_type="llm",
        name="Gemini",
        metadata={"ls_provider": "google_genai", "ls_model_name": model},
        process_inputs=_trace_inputs,
        process_outputs=_trace_outputs,
    )(request)


def _json_or_none(response: requests.Response) -> Any:
    try:
        return response.json()
    except ValueError:
        return None


def _error_detail(response: requests.Response) -> str:
    try:
        error = response.json().get("error", "")
    except (ValueError, AttributeError):
        return ""
    if isinstance(error, dict):
        return str(error.get("message", ""))
    return str(error)
