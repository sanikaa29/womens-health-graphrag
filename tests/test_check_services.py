from collections.abc import Callable
from types import SimpleNamespace
from typing import Any, ClassVar

import pytest
import requests
from neo4j.exceptions import AuthError, ServiceUnavailable
from pinecone.exceptions import UnauthorizedException

from backend.config import Settings
from scripts import check_services as cs
from scripts.check_services import CheckResult, Status

SECRETS = {
    "ncbi_api_key": "ncbi-secret-value",
    "pinecone_api_key": "pinecone-secret-value",
    "neo4j_password": "neo4j-secret-value",
    "google_api_key": "google-secret-value",
    "langsmith_api_key": "langsmith-secret-value",
}

ENV_KEYS = (
    "NCBI_API_KEY",
    "NCBI_EMAIL",
    "PINECONE_API_KEY",
    "PINECONE_INDEX",
    "NEO4J_URI",
    "NEO4J_USER",
    "NEO4J_PASSWORD",
    "OLLAMA_BASE_URL",
    "OLLAMA_MODEL",
    "ANSWER_LLM_PROVIDER",
    "GOOGLE_API_KEY",
    "GEMINI_MODEL",
    "LANGSMITH_API_KEY",
    "LANGSMITH_TRACING",
)


@pytest.fixture(autouse=True)
def clean_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for key in ENV_KEYS:
        monkeypatch.delenv(key, raising=False)


def make_settings(**overrides: Any) -> Settings:
    values: dict[str, Any] = {
        **SECRETS,
        "ncbi_email": "test@example.com",
        "pinecone_index": "womens-health",
        "ollama_model": "qwen3:8b",
        "gemini_model": "gemini-test",
        "langsmith_tracing": True,
    }
    values.update(overrides)
    return Settings(_env_file=None, **values)


class FakeResponse:
    def __init__(self, status_code: int = 200, payload: Any = None) -> None:
        self.status_code = status_code
        self._payload = payload
        self.content = b"" if payload is None else b"{}"

    def json(self) -> Any:
        if self._payload is None:
            raise ValueError("no JSON body")
        return self._payload

    def raise_for_status(self) -> None:
        if self.status_code >= 400:
            raise requests.HTTPError(f"HTTP {self.status_code}")


class HttpRecorder:
    """Replaces requests.get/post; each handler returns a FakeResponse or raises."""

    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []
        self.handlers: dict[str, Callable[..., FakeResponse]] = {}

    def on(self, url_part: str, handler: Callable[..., FakeResponse] | FakeResponse) -> None:
        self.handlers[url_part] = handler if callable(handler) else (lambda **_: handler)

    def __call__(self, url: str, **kwargs: Any) -> FakeResponse:
        self.calls.append({"url": url, **kwargs})
        for part, handler in self.handlers.items():
            if part in url:
                return handler(**kwargs)
        raise AssertionError(f"unexpected request to {url}")


def raising(exc: Exception) -> Callable[..., FakeResponse]:
    def handler(**_: Any) -> FakeResponse:
        raise exc

    return handler


@pytest.fixture
def http(monkeypatch: pytest.MonkeyPatch) -> HttpRecorder:
    recorder = HttpRecorder()
    monkeypatch.setattr(cs.requests, "get", recorder)
    monkeypatch.setattr(cs.requests, "post", recorder)
    return recorder


# Neo4j


class FakeDriver:
    def __init__(self, error: Exception | None = None, value: int = 1) -> None:
        self.error = error
        self.value = value
        self.kwargs: dict[str, Any] = {}

    def __enter__(self) -> "FakeDriver":
        return self

    def __exit__(self, *_: object) -> None:
        return None

    def session(self) -> "FakeDriver":
        return self

    def run(self, query: str) -> SimpleNamespace:
        if self.error is not None:
            raise self.error
        summary = SimpleNamespace(server=SimpleNamespace(agent="Neo4j/5.26.0"))
        return SimpleNamespace(single=lambda: {"ok": self.value}, consume=lambda: summary)


def patch_neo4j(monkeypatch: pytest.MonkeyPatch, driver: FakeDriver) -> FakeDriver:
    def factory(uri: str, **kwargs: Any) -> FakeDriver:
        driver.kwargs = {"uri": uri, **kwargs}
        return driver

    monkeypatch.setattr(cs, "GraphDatabase", SimpleNamespace(driver=factory))
    return driver


def test_neo4j_pass(monkeypatch: pytest.MonkeyPatch) -> None:
    driver = patch_neo4j(monkeypatch, FakeDriver())

    result = cs.check_neo4j(make_settings())

    assert result.status is Status.PASS
    assert "Neo4j/5.26.0" in result.detail
    assert driver.kwargs["auth"] == ("neo4j", SECRETS["neo4j_password"])
    assert driver.kwargs["connection_timeout"] == cs.TIMEOUT_S


def test_neo4j_unreachable_fails_with_fix(monkeypatch: pytest.MonkeyPatch) -> None:
    patch_neo4j(monkeypatch, FakeDriver(error=ServiceUnavailable("refused")))

    result = cs.check_neo4j(make_settings())

    assert result.status is Status.FAIL
    assert "start Docker Desktop, then make neo4j-up" in result.detail


def test_neo4j_auth_error_fails(monkeypatch: pytest.MonkeyPatch) -> None:
    patch_neo4j(monkeypatch, FakeDriver(error=AuthError("bad credentials")))

    result = cs.check_neo4j(make_settings())

    assert result.status is Status.FAIL
    assert "NEO4J_PASSWORD" in result.detail


def test_neo4j_unexpected_value_fails(monkeypatch: pytest.MonkeyPatch) -> None:
    patch_neo4j(monkeypatch, FakeDriver(value=2))

    assert cs.check_neo4j(make_settings()).status is Status.FAIL


def test_neo4j_missing_password() -> None:
    result = cs.check_neo4j(make_settings(neo4j_password=None))

    assert result.status is Status.FAIL
    assert result.detail == "set NEO4J_PASSWORD in .env"


# Pinecone


class FakePinecone:
    names: ClassVar[list[str]] = []
    error: ClassVar[Exception | None] = None
    init_kwargs: ClassVar[dict[str, Any]] = {}

    def __init__(self, **kwargs: Any) -> None:
        FakePinecone.init_kwargs = kwargs

    def list_indexes(self) -> SimpleNamespace:
        if FakePinecone.error is not None:
            raise FakePinecone.error
        return SimpleNamespace(names=lambda: list(FakePinecone.names))


@pytest.fixture
def pinecone(monkeypatch: pytest.MonkeyPatch) -> type[FakePinecone]:
    FakePinecone.names = []
    FakePinecone.error = None
    monkeypatch.setattr(cs, "Pinecone", FakePinecone)
    return FakePinecone


@pytest.mark.parametrize(
    ("names", "expected"),
    [(["womens-health"], "exists"), (["other"], "not created yet")],
)
def test_pinecone_pass(pinecone: type[FakePinecone], names: list[str], expected: str) -> None:
    pinecone.names = names

    result = cs.check_pinecone(make_settings())

    assert result.status is Status.PASS
    assert expected in result.detail
    assert pinecone.init_kwargs == {
        "api_key": SECRETS["pinecone_api_key"],
        "timeout": cs.TIMEOUT_S,
    }


def test_pinecone_rejected_key_fails(pinecone: type[FakePinecone]) -> None:
    pinecone.error = UnauthorizedException()

    result = cs.check_pinecone(make_settings())

    assert result.status is Status.FAIL
    assert "PINECONE_API_KEY" in result.detail


def test_pinecone_missing_key() -> None:
    result = cs.check_pinecone(make_settings(pinecone_api_key=None))

    assert result.status is Status.FAIL
    assert result.detail == "set PINECONE_API_KEY in .env"


# NCBI

EINFO_OK = {"einforesult": {"dbinfo": [{"dbname": "pubmed", "count": "41617035"}]}}


def test_ncbi_pass(http: HttpRecorder) -> None:
    http.on("einfo.fcgi", FakeResponse(200, EINFO_OK))

    result = cs.check_ncbi(make_settings())

    assert result.status is Status.PASS
    assert "41,617,035" in result.detail
    params = http.calls[0]["params"]
    assert params["api_key"] == SECRETS["ncbi_api_key"]
    assert params["email"] == "test@example.com"
    assert params["db"] == "pubmed"
    assert http.calls[0]["timeout"] == cs.TIMEOUT_S


@pytest.mark.parametrize(
    ("response", "expected"),
    [
        (FakeResponse(400, {"error": "API key invalid"}), "NCBI_API_KEY"),
        (FakeResponse(429, {}), "rate limited"),
        (FakeResponse(502, None), "HTTP 502"),
        (FakeResponse(200, {"einforesult": {}}), "no PubMed record count"),
    ],
)
def test_ncbi_bad_response_fails(http: HttpRecorder, response: FakeResponse, expected: str) -> None:
    http.on("einfo.fcgi", response)

    result = cs.check_ncbi(make_settings())

    assert result.status is Status.FAIL
    assert expected in result.detail


def test_ncbi_timeout_hides_url(http: HttpRecorder) -> None:
    url = f"{cs.NCBI_EINFO_URL}?api_key={SECRETS['ncbi_api_key']}"
    http.on("einfo.fcgi", raising(requests.Timeout(f"Read timed out: {url}")))

    result = cs.check_ncbi(make_settings())

    assert result.status is Status.FAIL
    assert "no response within 10 s" in result.detail
    assert SECRETS["ncbi_api_key"] not in result.detail


@pytest.mark.parametrize(
    ("overrides", "expected"),
    [
        ({"ncbi_api_key": None}, "set NCBI_API_KEY in .env"),
        ({"ncbi_email": None}, "set NCBI_EMAIL in .env"),
        ({"ncbi_api_key": None, "ncbi_email": None}, "set NCBI_API_KEY and NCBI_EMAIL in .env"),
    ],
)
def test_ncbi_missing_keys(http: HttpRecorder, overrides: dict[str, Any], expected: str) -> None:
    result = cs.check_ncbi(make_settings(**overrides))

    assert result.status is Status.FAIL
    assert result.detail == expected
    assert http.calls == []


# PubTator3


def biocjson(annotation_counts: list[int]) -> dict[str, Any]:
    passages = [{"annotations": [{"id": str(i)} for i in range(n)]} for n in annotation_counts]
    return {"PubTator3": [{"pmid": int(cs.PUBTATOR_PROBE_PMID), "passages": passages}]}


def test_pubtator_pass(http: HttpRecorder) -> None:
    http.on("biocjson", FakeResponse(200, biocjson([2, 3])))

    result = cs.check_pubtator(make_settings())

    assert result.status is Status.PASS
    assert "5 annotations" in result.detail
    assert http.calls[0]["params"] == {"pmids": cs.PUBTATOR_PROBE_PMID}


def test_pubtator_unwrapped_document_counts(http: HttpRecorder) -> None:
    document = biocjson([4])["PubTator3"][0]
    http.on("biocjson", FakeResponse(200, document))

    assert cs.check_pubtator(make_settings()).status is Status.PASS


def test_pubtator_no_annotations_fails(http: HttpRecorder) -> None:
    http.on("biocjson", FakeResponse(200, biocjson([0, 0])))

    result = cs.check_pubtator(make_settings())

    assert result.status is Status.FAIL
    assert "no annotations" in result.detail


@pytest.mark.parametrize(
    ("handler", "expected"),
    [
        (FakeResponse(503, None), "HTTP 503"),
        (raising(requests.ConnectionError("down")), "cannot connect"),
    ],
)
def test_pubtator_unavailable_fails(http: HttpRecorder, handler: Any, expected: str) -> None:
    http.on("biocjson", handler)

    result = cs.check_pubtator(make_settings())

    assert result.status is Status.FAIL
    assert expected in result.detail


# Ollama

TAGS = {"models": [{"name": "qwen3:8b"}, {"name": "nomic-embed-text:latest"}]}


def test_ollama_pass(http: HttpRecorder) -> None:
    http.on("/api/tags", FakeResponse(200, TAGS))
    http.on("/api/generate", FakeResponse(200, {"response": "OK", "done": True}))

    result = cs.check_ollama(make_settings(answer_llm_provider="ollama"))

    assert result.status is Status.PASS
    assert "'OK'" in result.detail
    generate = http.calls[1]
    assert generate["json"]["model"] == "qwen3:8b"
    assert generate["json"]["think"] is False
    assert generate["json"]["stream"] is False
    assert generate["timeout"] == cs.OLLAMA_GENERATE_TIMEOUT_S
    assert http.calls[0]["timeout"] == cs.TIMEOUT_S


def test_ollama_is_skipped_when_it_is_not_the_answer_provider(http: HttpRecorder) -> None:
    result = cs.check_ollama(make_settings(answer_llm_provider="gemini"))

    assert result.status is Status.SKIP
    assert result.detail == "not used: ANSWER_LLM_PROVIDER is gemini"
    assert http.calls == []


def test_ollama_down_does_not_fail_when_gemini_answers(http: HttpRecorder) -> None:
    http.on("/api/tags", raising(requests.ConnectionError("refused")))

    settings = make_settings(answer_llm_provider="gemini")

    results = cs.run_checks(settings, {cs.OLLAMA: cs.check_ollama})

    assert results[0].status is Status.SKIP
    assert cs.exit_code(results, cs.required_checks(settings)) == 0


def test_ollama_down_fails_when_it_answers(http: HttpRecorder) -> None:
    http.on("/api/tags", raising(requests.ConnectionError("refused")))

    settings = make_settings(answer_llm_provider="ollama")

    results = cs.run_checks(settings, {cs.OLLAMA: cs.check_ollama})

    assert results[0].status is Status.FAIL
    assert cs.exit_code(results, cs.required_checks(settings)) == 1


def test_ollama_untagged_model_matches_latest(http: HttpRecorder) -> None:
    http.on("/api/tags", FakeResponse(200, TAGS))
    http.on("/api/generate", FakeResponse(200, {"response": "OK"}))

    result = cs.check_ollama(
        make_settings(answer_llm_provider="ollama", ollama_model="nomic-embed-text")
    )

    assert result.status is Status.PASS


def test_ollama_not_running_fails(http: HttpRecorder) -> None:
    http.on("/api/tags", raising(requests.ConnectionError("refused")))

    result = cs.check_ollama(make_settings(answer_llm_provider="ollama"))

    assert result.status is Status.FAIL
    assert "open the Ollama app" in result.detail


def test_ollama_model_not_pulled_fails(http: HttpRecorder) -> None:
    http.on("/api/tags", FakeResponse(200, {"models": [{"name": "other:7b"}]}))

    result = cs.check_ollama(make_settings(answer_llm_provider="ollama"))

    assert result.status is Status.FAIL
    assert result.detail == "model qwen3:8b not pulled: run ollama pull qwen3:8b"
    assert len(http.calls) == 1


@pytest.mark.parametrize(
    ("handler", "expected"),
    [
        (raising(requests.Timeout("slow")), "no response within 60 s"),
        (FakeResponse(500, {"error": "model failed to load"}), "model failed to load"),
        (FakeResponse(500, None), "HTTP 500"),
    ],
)
def test_ollama_generate_failure(http: HttpRecorder, handler: Any, expected: str) -> None:
    http.on("/api/tags", FakeResponse(200, TAGS))
    http.on("/api/generate", handler)

    result = cs.check_ollama(make_settings(answer_llm_provider="ollama"))

    assert result.status is Status.FAIL
    assert expected in result.detail


# Gemini


def test_gemini_skipped_without_key_when_ollama_answers(http: HttpRecorder) -> None:
    result = cs.check_gemini(make_settings(google_api_key=None, answer_llm_provider="ollama"))

    assert result.status is Status.SKIP
    assert http.calls == []


def test_gemini_missing_key_fails_when_it_answers(http: HttpRecorder) -> None:
    settings = make_settings(google_api_key=None, answer_llm_provider="gemini")

    results = cs.run_checks(settings, {cs.GEMINI: cs.check_gemini})

    assert results[0].status is Status.FAIL
    assert results[0].detail == "set GOOGLE_API_KEY in .env"
    assert cs.exit_code(results, cs.required_checks(settings)) == 1
    assert http.calls == []


def test_gemini_down_fails_when_it_answers(http: HttpRecorder) -> None:
    http.on(":generateContent", raising(requests.ConnectionError("refused")))
    settings = make_settings(answer_llm_provider="gemini")

    results = cs.run_checks(settings, {cs.GEMINI: cs.check_gemini})

    assert results[0].status is Status.FAIL
    assert cs.exit_code(results, cs.required_checks(settings)) == 1


def test_gemini_down_does_not_fail_when_ollama_answers(http: HttpRecorder) -> None:
    http.on(":generateContent", raising(requests.ConnectionError("refused")))
    settings = make_settings(answer_llm_provider="ollama")

    results = cs.run_checks(settings, {cs.GEMINI: cs.check_gemini})

    assert results[0].status is Status.FAIL
    assert cs.exit_code(results, cs.required_checks(settings)) == 0


def test_gemini_missing_model() -> None:
    result = cs.check_gemini(make_settings(gemini_model=None))

    assert result.status is Status.FAIL
    assert result.detail == "set GEMINI_MODEL in .env"


def test_gemini_pass_sends_key_in_header(http: HttpRecorder) -> None:
    http.on(":generateContent", FakeResponse(200, {"candidates": []}))

    result = cs.check_gemini(make_settings())

    assert result.status is Status.PASS
    call = http.calls[0]
    assert call["headers"] == {"x-goog-api-key": SECRETS["google_api_key"]}
    assert SECRETS["google_api_key"] not in call["url"]
    assert call["url"].endswith("/gemini-test:generateContent")


@pytest.mark.parametrize(
    ("status", "expected"),
    [(403, "GOOGLE_API_KEY"), (404, "GEMINI_MODEL"), (429, "quota")],
)
def test_gemini_error_fails(http: HttpRecorder, status: int, expected: str) -> None:
    http.on(":generateContent", FakeResponse(status, {}))

    result = cs.check_gemini(make_settings())

    assert result.status is Status.FAIL
    assert expected in result.detail


def test_gemini_error_includes_redacted_message(http: HttpRecorder) -> None:
    message = (
        "This model models/gemini-test is no longer available to new users. "
        f"Request key {SECRETS['google_api_key']} was valid."
    )
    http.on(":generateContent", FakeResponse(404, {"error": {"code": 404, "message": message}}))

    result = cs.check_gemini(make_settings())

    assert result.status is Status.FAIL
    assert "no longer available to new users" in result.detail
    assert "[redacted]" in result.detail
    assert SECRETS["google_api_key"] not in result.detail


def test_gemini_error_message_is_truncated(http: HttpRecorder) -> None:
    http.on(":generateContent", FakeResponse(400, {"error": {"message": "x" * 500}}))

    result = cs.check_gemini(make_settings())

    assert "x" * cs.GEMINI_MESSAGE_MAX_CHARS not in result.detail
    assert result.detail.endswith("...)")


def test_gemini_error_without_json_body(http: HttpRecorder) -> None:
    http.on(":generateContent", FakeResponse(503, None))

    result = cs.check_gemini(make_settings())

    assert result.detail == "HTTP 503: retry later"


# LangSmith


def test_langsmith_skipped_when_tracing_off(http: HttpRecorder) -> None:
    result = cs.check_langsmith(make_settings(langsmith_tracing=False))

    assert result.status is Status.SKIP
    assert http.calls == []


def test_langsmith_missing_key() -> None:
    result = cs.check_langsmith(make_settings(langsmith_api_key=None))

    assert result.status is Status.FAIL
    assert result.detail == "set LANGSMITH_API_KEY in .env"


def test_langsmith_pass(http: HttpRecorder) -> None:
    http.on("/sessions", FakeResponse(200, []))

    result = cs.check_langsmith(make_settings())

    assert result.status is Status.PASS
    assert http.calls[0]["headers"] == {"x-api-key": SECRETS["langsmith_api_key"]}


def test_langsmith_rejected_key_fails(http: HttpRecorder) -> None:
    http.on("/sessions", FakeResponse(401, {}))

    result = cs.check_langsmith(make_settings())

    assert result.status is Status.FAIL
    assert "LANGSMITH_API_KEY" in result.detail


# Runner, exit code and output


def result(name: str, status: Status) -> CheckResult:
    return CheckResult(name=name, status=status, detail="detail")


def all_results(status: Status) -> list[CheckResult]:
    return [result(name, status) for name in cs.CHECKS]


@pytest.mark.parametrize(
    ("provider", "expected"),
    [
        ("gemini", {cs.NEO4J, cs.PINECONE, cs.NCBI, cs.PUBTATOR, cs.GEMINI}),
        ("ollama", {cs.NEO4J, cs.PINECONE, cs.NCBI, cs.PUBTATOR, cs.OLLAMA}),
    ],
)
def test_required_checks_include_the_answer_provider(provider: str, expected: set[str]) -> None:
    assert cs.required_checks(make_settings(answer_llm_provider=provider)) == expected


@pytest.mark.parametrize("provider", ["gemini", "ollama"])
def test_exit_code_fails_on_required_check(provider: str) -> None:
    required = cs.required_checks(make_settings(answer_llm_provider=provider))
    for name in required:
        results = [result(n, Status.FAIL if n == name else Status.PASS) for n in cs.CHECKS]

        assert cs.exit_code(results, required) == 1, name


@pytest.mark.parametrize(
    ("provider", "name"),
    [("gemini", cs.OLLAMA), ("gemini", cs.LANGSMITH), ("ollama", cs.GEMINI)],
)
def test_exit_code_ignores_optional_failures(provider: str, name: str) -> None:
    required = cs.required_checks(make_settings(answer_llm_provider=provider))
    results = [result(n, Status.FAIL if n == name else Status.PASS) for n in cs.CHECKS]

    assert cs.exit_code(results, required) == 0


def test_exit_code_passes_with_skips() -> None:
    results = all_results(Status.PASS)
    results[-1] = result(cs.LANGSMITH, Status.SKIP)

    assert cs.exit_code(results, cs.required_checks(make_settings())) == 0


def test_run_checks_reports_unexpected_errors_by_type() -> None:
    def broken(_: Settings) -> CheckResult:
        raise RuntimeError(f"leaked {SECRETS['pinecone_api_key']}")

    results = cs.run_checks(make_settings(), {cs.PINECONE: broken})

    assert results == [
        CheckResult(name=cs.PINECONE, status=Status.FAIL, detail="unexpected RuntimeError")
    ]


def test_format_table_aligns_columns() -> None:
    results = [
        CheckResult(name="Neo4j", status=Status.PASS, detail="ok", latency_ms=12.4),
        CheckResult(name="PubTator3", status=Status.SKIP, detail="skipped"),
    ]

    lines = cs.format_table(results).splitlines()

    assert lines[0].split() == ["Service", "Status", "Latency", "Detail"]
    detail_column = lines[0].index("Detail")
    assert all(line[detail_column:].strip() for line in (lines[2], lines[3]))
    assert lines[2].index("ok") == lines[3].index("skipped") == detail_column
    assert "12 ms" in lines[2]
    assert " - " in lines[3]


def test_main_prints_table_without_secrets(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    http: HttpRecorder,
    pinecone: type[FakePinecone],
) -> None:
    patch_neo4j(monkeypatch, FakeDriver(error=AuthError("bad credentials")))
    pinecone.error = UnauthorizedException()
    for part in ("einfo.fcgi", "biocjson", "/api/tags", ":generateContent", "/sessions"):
        http.on(part, raising(requests.ConnectionError("refused")))
    monkeypatch.setattr(cs, "get_settings", make_settings)

    code = cs.main()

    output = capsys.readouterr().out
    assert code == 1
    for name in cs.CHECKS:
        assert name in output
    for secret in SECRETS.values():
        assert secret not in output


def test_main_returns_zero_when_required_checks_pass(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(cs, "get_settings", make_settings)
    monkeypatch.setattr(cs, "run_checks", lambda _: all_results(Status.PASS))

    assert cs.main() == 0
    assert "PASS" in capsys.readouterr().out
