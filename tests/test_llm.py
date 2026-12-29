from typing import Any

import pytest
import requests
from pydantic import SecretStr

from backend.config import Settings
from backend.llm import (
    GEMINI_THINKING_LEVEL,
    MAX_ATTEMPTS,
    MAX_OUTPUT_TOKENS,
    MAX_RATE_LIMIT_WAIT,
    DailyQuotaError,
    LLMClient,
    LLMError,
    RateLimiter,
    RateLimitError,
    TransientLLMError,
    shared_limiter,
)

API_KEY = "secret-gemini-key"


class FakeResponse:
    def __init__(self, status_code: int, body: Any) -> None:
        self.status_code = status_code
        self._body = body

    def json(self) -> Any:
        if isinstance(self._body, Exception):
            raise self._body
        return self._body


class FakeSession:
    def __init__(self, *replies: FakeResponse | Exception) -> None:
        self.replies = list(replies)
        self.calls: list[dict[str, Any]] = []

    def post(self, url: str, **kwargs: Any) -> FakeResponse:
        self.calls.append({"url": url, **kwargs})
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return reply


def settings(**overrides: Any) -> Settings:
    values: dict[str, Any] = {
        "google_api_key": SecretStr(API_KEY),
        "gemini_model": "gemini-test",
        "ollama_model": "local-test",
        "ollama_base_url": "http://ollama.test:11434/",
        "llm_connect_timeout": 3.0,
        "llm_read_timeout": 45.0,
    }
    values.update(overrides)
    return Settings(_env_file=None, **values)


def gemini_reply(
    text: str = "Answer [PMID:1].", finish: str = "STOP", thoughts: int | None = None
) -> FakeResponse:
    usage: dict[str, int] = {"promptTokenCount": 1200, "candidatesTokenCount": 300}
    if thoughts is not None:
        usage["thoughtsTokenCount"] = thoughts
    return FakeResponse(
        200,
        {
            "candidates": [{"content": {"parts": [{"text": text}]}, "finishReason": finish}],
            "usageMetadata": usage,
        },
    )


def ollama_reply(text: str = "Local answer.", done_reason: str = "stop") -> FakeResponse:
    return FakeResponse(
        200,
        {
            "message": {"role": "assistant", "content": text},
            "done_reason": done_reason,
            "prompt_eval_count": 900,
            "eval_count": 150,
        },
    )


def client(session: FakeSession, sleep: Any = lambda _: None, **overrides: Any) -> LLMClient:
    ticks = iter([10.0, 10.25])
    return LLMClient(
        settings(**overrides),
        session=session,
        sleep=sleep,
        clock=lambda: next(ticks),
        limiter=RateLimiter(60, sleep=lambda _: None),
    )


def test_gemini_request() -> None:
    session = FakeSession(gemini_reply())

    client(session).generate("system rules", "question and sources")

    [call] = session.calls
    assert call["url"].endswith("/models/gemini-test:generateContent")
    assert call["headers"] == {"x-goog-api-key": API_KEY}
    assert API_KEY not in call["url"]
    assert call["timeout"] == (3.0, 45.0)
    body = call["json"]
    assert body["systemInstruction"] == {"parts": [{"text": "system rules"}]}
    assert body["contents"] == [{"role": "user", "parts": [{"text": "question and sources"}]}]
    assert body["generationConfig"] == {
        "temperature": 0,
        "maxOutputTokens": MAX_OUTPUT_TOKENS,
        "thinkingConfig": {"thinkingLevel": GEMINI_THINKING_LEVEL},
    }


def test_gemini_result() -> None:
    result = client(
        FakeSession(gemini_reply(" Answer [PMID:1]. ")),
        llm_input_price_per_m=0.5,
        llm_output_price_per_m=2.0,
    ).generate("s", "p")

    assert result.text == "Answer [PMID:1]."
    assert (result.input_tokens, result.output_tokens) == (1200, 300)
    assert result.model == "gemini-test"
    assert result.latency_ms == pytest.approx(250)
    assert result.finish_reason == "STOP"
    assert not result.truncated
    assert result.cost_usd == pytest.approx((1200 * 0.5 + 300 * 2.0) / 1_000_000)


def test_cost_is_zero_without_prices() -> None:
    assert client(FakeSession(gemini_reply())).generate("s", "p").cost_usd == 0.0


def test_gemini_thinking_tokens_count_as_output() -> None:
    result = client(FakeSession(gemini_reply(thoughts=40))).generate("s", "p")
    assert result.output_tokens == 340


def test_gemini_thought_parts_are_not_part_of_the_answer() -> None:
    reply = FakeResponse(
        200,
        {
            "candidates": [
                {
                    "content": {
                        "parts": [{"text": "reasoning", "thought": True}, {"text": "Final."}]
                    },
                    "finishReason": "STOP",
                }
            ],
            "usageMetadata": {},
        },
    )
    assert client(FakeSession(reply)).generate("s", "p").text == "Final."


@pytest.mark.parametrize(
    ("reply", "finish_reason", "truncated"),
    [
        (gemini_reply(finish="MAX_TOKENS"), "MAX_TOKENS", True),
        (gemini_reply(finish="STOP"), "STOP", False),
    ],
)
def test_gemini_finish_reason(reply: FakeResponse, finish_reason: str, truncated: bool) -> None:
    result = client(FakeSession(reply)).generate("s", "p")
    assert (result.finish_reason, result.truncated) == (finish_reason, truncated)


def test_ollama_request_and_result() -> None:
    session = FakeSession(ollama_reply())

    result = client(session, answer_llm_provider="ollama").generate("system rules", "prompt")

    [call] = session.calls
    assert call["url"] == "http://ollama.test:11434/api/chat"
    assert call["timeout"] == (3.0, 45.0)
    assert call["json"] == {
        "model": "local-test",
        "messages": [
            {"role": "system", "content": "system rules"},
            {"role": "user", "content": "prompt"},
        ],
        "stream": False,
        "think": False,
        "options": {"temperature": 0, "num_predict": MAX_OUTPUT_TOKENS},
    }
    assert result.text == "Local answer."
    assert (result.input_tokens, result.output_tokens) == (900, 150)
    assert (result.model, result.finish_reason, result.truncated) == ("local-test", "stop", False)


def test_ollama_context_window_is_sent_when_set() -> None:
    session = FakeSession(ollama_reply())

    client(session, answer_llm_provider="ollama", ollama_num_ctx=16384).generate("s", "p")

    assert session.calls[0]["json"]["options"]["num_ctx"] == 16384


def test_ollama_length_limit_is_truncation() -> None:
    result = client(
        FakeSession(ollama_reply(done_reason="length")), answer_llm_provider="ollama"
    ).generate("s", "p")
    assert (result.finish_reason, result.truncated) == ("length", True)


def test_ollama_needs_no_google_key() -> None:
    llm = client(FakeSession(ollama_reply()), answer_llm_provider="ollama", google_api_key=None)
    assert llm.generate("s", "p").text == "Local answer."


@pytest.mark.parametrize(
    "failure",
    [
        FakeResponse(429, {"error": {"message": "quota"}}),
        FakeResponse(503, {"error": {"message": "overloaded"}}),
        requests.Timeout("read timed out"),
        requests.ConnectionError("refused"),
    ],
)
def test_transient_failures_are_retried(failure: FakeResponse | Exception) -> None:
    session = FakeSession(failure, gemini_reply())
    assert client(session).generate("s", "p").text == "Answer [PMID:1]."
    assert len(session.calls) == 2


def test_retries_stop_after_max_attempts() -> None:
    session = FakeSession(*[FakeResponse(503, {})] * MAX_ATTEMPTS)
    with pytest.raises(LLMError, match="Gemini returned HTTP 503"):
        client(session).generate("s", "p")
    assert len(session.calls) == MAX_ATTEMPTS


def test_timeouts_end_in_a_clear_error() -> None:
    session = FakeSession(*[requests.Timeout("read timed out")] * MAX_ATTEMPTS)
    with pytest.raises(LLMError, match="Gemini did not respond in time"):
        client(session).generate("s", "p")


def test_client_errors_are_not_retried() -> None:
    session = FakeSession(FakeResponse(400, {"error": {"message": "bad request"}}), gemini_reply())
    with pytest.raises(LLMError, match="HTTP 400: bad request"):
        client(session).generate("s", "p")
    assert len(session.calls) == 1


def test_the_api_key_never_appears_in_errors() -> None:
    reply = FakeResponse(403, {"error": {"message": f"API key {API_KEY} is not valid"}})
    with pytest.raises(LLMError) as caught:
        client(FakeSession(reply)).generate("s", "p")
    assert API_KEY not in str(caught.value)
    assert "[redacted]" in str(caught.value)


@pytest.mark.parametrize(
    ("body", "message"),
    [
        ({"candidates": [], "promptFeedback": {"blockReason": "SAFETY"}}, "blocked: SAFETY"),
        ({"candidates": [{"content": {"parts": []}, "finishReason": "SAFETY"}]}, "empty answer"),
    ],
)
def test_gemini_without_an_answer(body: dict[str, Any], message: str) -> None:
    with pytest.raises(LLMError, match=message):
        client(FakeSession(FakeResponse(200, body))).generate("s", "p")


def test_response_that_is_not_json() -> None:
    reply = FakeResponse(200, ValueError("not json"))
    with pytest.raises(LLMError, match="not JSON"):
        client(FakeSession(reply)).generate("s", "p")


def test_gemini_needs_a_key() -> None:
    with pytest.raises(LLMError, match="GOOGLE_API_KEY"):
        LLMClient(settings(google_api_key=None), session=FakeSession())


SCHEMA = {"type": "object", "properties": {"claims": {"type": "array"}}, "required": ["claims"]}


def test_gemini_json_output_request() -> None:
    session = FakeSession(gemini_reply('{"claims": []}'))

    result = client(session).generate("s", "p", json_schema=SCHEMA, max_output_tokens=4096)

    config = session.calls[0]["json"]["generationConfig"]
    assert config["responseMimeType"] == "application/json"
    assert config["responseJsonSchema"] == SCHEMA
    assert config["maxOutputTokens"] == 4096
    assert config["thinkingConfig"] == {"thinkingLevel": GEMINI_THINKING_LEVEL}
    assert result.text == '{"claims": []}'


def test_ollama_json_output_request() -> None:
    session = FakeSession(ollama_reply('{"claims": []}'))

    client(session, answer_llm_provider="ollama").generate(
        "s", "p", json_schema=SCHEMA, max_output_tokens=4096
    )

    body = session.calls[0]["json"]
    assert body["format"] == SCHEMA
    assert body["options"] == {"temperature": 0, "num_predict": 4096}
    assert body["think"] is False


def test_plain_requests_ask_for_no_json() -> None:
    gemini, ollama = FakeSession(gemini_reply()), FakeSession(ollama_reply())

    client(gemini).generate("s", "p")
    client(ollama, answer_llm_provider="ollama").generate("s", "p")

    assert "responseMimeType" not in gemini.calls[0]["json"]["generationConfig"]
    assert "format" not in ollama.calls[0]["json"]


def test_provider_argument_overrides_the_answer_provider() -> None:
    session = FakeSession(ollama_reply())

    llm = LLMClient(
        settings(answer_llm_provider="gemini", google_api_key=None),
        provider="ollama",
        session=session,
    )

    assert (llm.provider, llm.model) == ("ollama", "local-test")
    assert llm.generate("s", "p").text == "Local answer."
    assert session.calls[0]["url"] == "http://ollama.test:11434/api/chat"


def test_errors_carry_the_http_status() -> None:
    quota = FakeResponse(429, {"error": {"message": "quota exceeded"}})
    with pytest.raises(LLMError) as raised:
        client(FakeSession(quota, quota, quota)).generate("s", "p")
    assert raised.value.status_code == 429

    with pytest.raises(LLMError) as raised:
        client(FakeSession(FakeResponse(400, {"error": "bad request"}))).generate("s", "p")
    assert raised.value.status_code == 400


def test_connection_errors_have_no_http_status() -> None:
    error = requests.ConnectionError("refused")
    with pytest.raises(LLMError) as raised:
        client(FakeSession(error, error, error)).generate("s", "p")
    assert raised.value.status_code is None


def quota_body(quota_id: str, retry_delay: str | None = "45s") -> dict[str, Any]:
    """The shape of a real Gemini 429 body."""
    details: list[dict[str, Any]] = [
        {
            "@type": "type.googleapis.com/google.rpc.Help",
            "links": [{"url": "https://aistudio.google.com/docs/rate-limits"}],
        },
        {
            "@type": "type.googleapis.com/google.rpc.QuotaFailure",
            "violations": [
                {
                    "quotaMetric": "generativelanguage.googleapis.com/"
                    "generate_content_free_tier_requests",
                    "quotaId": quota_id,
                    "quotaDimensions": {"model": "gemini-test", "location": "global"},
                    "quotaValue": "15",
                }
            ],
        },
    ]
    if retry_delay is not None:
        details.append(
            {"@type": "type.googleapis.com/google.rpc.RetryInfo", "retryDelay": retry_delay}
        )
    return {
        "error": {
            "code": 429,
            "message": "You exceeded your current quota.",
            "status": "RESOURCE_EXHAUSTED",
            "details": details,
        }
    }


PER_MINUTE = "GenerateRequestsPerMinutePerProjectPerModel-FreeTier"
PER_DAY = "GenerateRequestsPerDayPerProjectPerModel-FreeTier"


def test_a_per_minute_limit_is_retried_after_the_delay_gemini_asks_for() -> None:
    session = FakeSession(FakeResponse(429, quota_body(PER_MINUTE)), gemini_reply())
    waits: list[float] = []

    result = client(session, sleep=waits.append).generate("s", "p")

    assert result.text == "Answer [PMID:1]."
    assert waits == [45.0]


def test_a_per_minute_limit_that_persists_raises_a_rate_limit_error() -> None:
    limited = FakeResponse(429, quota_body(PER_MINUTE, "300s"))
    waits: list[float] = []

    with pytest.raises(RateLimitError) as raised:
        client(FakeSession(*[limited] * MAX_ATTEMPTS), sleep=waits.append).generate("s", "p")

    assert raised.value.retry_after == 300.0
    assert raised.value.quota_ids == [PER_MINUTE]
    assert waits == [MAX_RATE_LIMIT_WAIT] * (MAX_ATTEMPTS - 1)


def test_a_daily_quota_is_not_retried() -> None:
    session = FakeSession(FakeResponse(429, quota_body(PER_DAY, "80902s")))

    with pytest.raises(DailyQuotaError) as raised:
        client(session).generate("s", "p")

    assert len(session.calls) == 1
    assert raised.value.status_code == 429
    assert raised.value.quota_ids == [PER_DAY]


def test_a_429_without_quota_details_stays_transient() -> None:
    quota = FakeResponse(429, {"error": {"message": "quota exceeded"}})

    with pytest.raises(TransientLLMError) as raised:
        client(FakeSession(quota, quota, quota)).generate("s", "p")

    assert not isinstance(raised.value, RateLimitError | DailyQuotaError)


def test_the_limiter_spaces_calls_evenly() -> None:
    now = [100.0]
    slept: list[float] = []

    def sleep(seconds: float) -> None:
        slept.append(round(seconds, 4))
        now[0] += seconds

    limiter = RateLimiter(12, clock=lambda: now[0], sleep=sleep)

    assert [limiter.wait() for _ in range(3)] == [0.0, 5.0, 5.0]
    now[0] += 30.0
    assert limiter.wait() == 0.0
    assert slept == [5.0, 5.0]


def test_every_gemini_request_waits_for_the_limiter() -> None:
    class CountingLimiter(RateLimiter):
        calls = 0

        def wait(self) -> float:
            self.calls += 1
            return 0.0

    limiter = CountingLimiter(14)
    session = FakeSession(FakeResponse(503, {"error": "busy"}), gemini_reply())
    llm = LLMClient(settings(), session=session, sleep=lambda _: None, limiter=limiter)

    llm.generate("s", "p")

    assert limiter.calls == 2


def test_gemini_clients_for_one_model_share_a_limiter() -> None:
    first = shared_limiter("gemini-shared-test", 14)

    assert shared_limiter("gemini-shared-test", 30) is first
    assert first.interval == pytest.approx(60 / 14)
    assert shared_limiter("gemini-other-test", 14) is not first
    assert Settings(_env_file=None).gemini_requests_per_minute == 14
