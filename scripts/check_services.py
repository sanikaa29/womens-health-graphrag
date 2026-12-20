import sys
from collections.abc import Callable
from enum import StrEnum
from time import perf_counter
from typing import Any

import requests
from neo4j import GraphDatabase
from neo4j.exceptions import AuthError, ServiceUnavailable
from pinecone import Pinecone
from pinecone.exceptions import ForbiddenException, UnauthorizedException
from pydantic import BaseModel

from backend.config import Settings, get_settings

TIMEOUT_S = 10
OLLAMA_GENERATE_TIMEOUT_S = 60

NCBI_EINFO_URL = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/einfo.fcgi"
NCBI_TOOL = "womens-health-graphrag"
PUBTATOR_EXPORT_URL = (
    "https://www.ncbi.nlm.nih.gov/research/pubtator3-api/publications/export/biocjson"
)
PUBTATOR_PROBE_PMID = "37580861"
GEMINI_API_URL = "https://generativelanguage.googleapis.com/v1beta/models"
GEMINI_MESSAGE_MAX_CHARS = 200
LANGSMITH_API_URL = "https://api.smith.langchain.com/api/v1"

NEO4J = "Neo4j"
PINECONE = "Pinecone"
NCBI = "NCBI"
PUBTATOR = "PubTator3"
OLLAMA = "Ollama"
GEMINI = "Gemini"
LANGSMITH = "LangSmith"

ALWAYS_REQUIRED = frozenset({NEO4J, PINECONE, NCBI, PUBTATOR})
PROVIDER_CHECKS = {"gemini": GEMINI, "ollama": OLLAMA}


class Status(StrEnum):
    PASS = "PASS"
    FAIL = "FAIL"
    SKIP = "SKIP"


class CheckResult(BaseModel):
    name: str
    status: Status
    detail: str
    latency_ms: float | None = None


def _elapsed_ms(start: float) -> float:
    return (perf_counter() - start) * 1000


def _missing(name: str, *keys: str) -> CheckResult:
    return CheckResult(name=name, status=Status.FAIL, detail=f"set {' and '.join(keys)} in .env")


# Exception text from requests can contain the full request URL, which carries the
# NCBI api_key, so only the exception type is ever reported.
def _request_failure(name: str, exc: requests.RequestException, timeout: int, hint: str) -> str:
    if isinstance(exc, requests.Timeout):
        return f"no response within {timeout} s: {hint}"
    if isinstance(exc, requests.ConnectionError):
        return f"cannot connect: {hint}"
    return f"{type(exc).__name__}: {hint}"


def check_neo4j(settings: Settings) -> CheckResult:
    if settings.neo4j_password is None:
        return _missing(NEO4J, "NEO4J_PASSWORD")

    start = perf_counter()
    auth = (settings.neo4j_user, settings.neo4j_password.get_secret_value())
    try:
        # An auto-commit session query runs once; execute_query would retry for 30 s.
        with (
            GraphDatabase.driver(
                settings.neo4j_uri,
                auth=auth,
                connection_timeout=TIMEOUT_S,
                connection_acquisition_timeout=TIMEOUT_S,
            ) as driver,
            driver.session() as session,
        ):
            result = session.run("RETURN 1 AS ok")
            record = result.single()
            agent = result.consume().server.agent
    except AuthError:
        return CheckResult(
            name=NEO4J,
            status=Status.FAIL,
            detail=(
                "authentication failed: NEO4J_USER and NEO4J_PASSWORD must match the "
                "credentials data/neo4j was created with"
            ),
            latency_ms=_elapsed_ms(start),
        )
    except ServiceUnavailable:
        return CheckResult(
            name=NEO4J,
            status=Status.FAIL,
            detail=(
                f"not reachable at {settings.neo4j_uri}: start Docker Desktop, then make neo4j-up"
            ),
            latency_ms=_elapsed_ms(start),
        )

    latency = _elapsed_ms(start)
    if record is None or record["ok"] != 1:
        return CheckResult(
            name=NEO4J,
            status=Status.FAIL,
            detail="RETURN 1 gave an unexpected result",
            latency_ms=latency,
        )
    return CheckResult(
        name=NEO4J,
        status=Status.PASS,
        detail=f"{agent} at {settings.neo4j_uri}",
        latency_ms=latency,
    )


def check_pinecone(settings: Settings) -> CheckResult:
    if settings.pinecone_api_key is None:
        return _missing(PINECONE, "PINECONE_API_KEY")

    start = perf_counter()
    try:
        client = Pinecone(api_key=settings.pinecone_api_key.get_secret_value(), timeout=TIMEOUT_S)
        names = client.list_indexes().names()
    except (UnauthorizedException, ForbiddenException):
        return CheckResult(
            name=PINECONE,
            status=Status.FAIL,
            detail="API key rejected: check PINECONE_API_KEY in .env",
            latency_ms=_elapsed_ms(start),
        )

    index_state = "exists" if settings.pinecone_index in names else "not created yet"
    return CheckResult(
        name=PINECONE,
        status=Status.PASS,
        detail=f"{len(names)} index(es); '{settings.pinecone_index}' {index_state}",
        latency_ms=_elapsed_ms(start),
    )


def _einfo_count(payload: dict[str, Any]) -> str | None:
    dbinfo = payload.get("einforesult", {}).get("dbinfo")
    if isinstance(dbinfo, list):
        dbinfo = dbinfo[0] if dbinfo else None
    if not isinstance(dbinfo, dict):
        return None
    count = dbinfo.get("count")
    return str(count) if count else None


def check_ncbi(settings: Settings) -> CheckResult:
    api_key = settings.ncbi_api_key
    if api_key is None or not settings.ncbi_email:
        missing = [
            key
            for key, value in (("NCBI_API_KEY", api_key), ("NCBI_EMAIL", settings.ncbi_email))
            if not value
        ]
        return _missing(NCBI, *missing)

    params = {
        "db": "pubmed",
        "retmode": "json",
        "api_key": api_key.get_secret_value(),
        "email": settings.ncbi_email,
        "tool": NCBI_TOOL,
    }
    start = perf_counter()
    try:
        response = requests.get(NCBI_EINFO_URL, params=params, timeout=TIMEOUT_S)
    except requests.RequestException as exc:
        detail = _request_failure(NCBI, exc, TIMEOUT_S, "check the internet connection")
        return CheckResult(
            name=NCBI, status=Status.FAIL, detail=detail, latency_ms=_elapsed_ms(start)
        )
    latency = _elapsed_ms(start)

    if response.status_code == 429:
        detail = "rate limited (HTTP 429): wait a few seconds and retry"
    elif response.status_code in (400, 401, 403):
        detail = f"request rejected (HTTP {response.status_code}): check NCBI_API_KEY in .env"
    elif response.status_code != 200:
        detail = f"HTTP {response.status_code}: E-utilities may be down, retry later"
    else:
        count = _einfo_count(response.json())
        if count is None:
            detail = "response has no PubMed record count"
        else:
            return CheckResult(
                name=NCBI,
                status=Status.PASS,
                detail=f"PubMed has {int(count):,} records",
                latency_ms=latency,
            )
    return CheckResult(name=NCBI, status=Status.FAIL, detail=detail, latency_ms=latency)


def _count_annotations(payload: Any) -> int:
    # The export endpoint wraps documents in {"PubTator3": [...]}; a bare document
    # or list is accepted too.
    if isinstance(payload, dict):
        documents = payload.get("PubTator3", [payload])
    elif isinstance(payload, list):
        documents = payload
    else:
        return 0
    return sum(
        len(passage.get("annotations", []))
        for document in documents
        for passage in document.get("passages", [])
    )


def check_pubtator(settings: Settings) -> CheckResult:
    start = perf_counter()
    try:
        response = requests.get(
            PUBTATOR_EXPORT_URL, params={"pmids": PUBTATOR_PROBE_PMID}, timeout=TIMEOUT_S
        )
    except requests.RequestException as exc:
        detail = _request_failure(PUBTATOR, exc, TIMEOUT_S, "check the internet connection")
        return CheckResult(
            name=PUBTATOR, status=Status.FAIL, detail=detail, latency_ms=_elapsed_ms(start)
        )
    latency = _elapsed_ms(start)

    if response.status_code != 200:
        return CheckResult(
            name=PUBTATOR,
            status=Status.FAIL,
            detail=f"HTTP {response.status_code}: PubTator3 may be down, retry later",
            latency_ms=latency,
        )
    count = _count_annotations(response.json())
    if count == 0:
        return CheckResult(
            name=PUBTATOR,
            status=Status.FAIL,
            detail=f"PMID {PUBTATOR_PROBE_PMID} returned no annotations",
            latency_ms=latency,
        )
    return CheckResult(
        name=PUBTATOR,
        status=Status.PASS,
        detail=f"PMID {PUBTATOR_PROBE_PMID}: {count} annotations",
        latency_ms=latency,
    )


def _model_pulled(model: str, available: set[str]) -> bool:
    return model in available or (":" not in model and f"{model}:latest" in available)


def check_ollama(settings: Settings) -> CheckResult:
    # Ollama is required only when it answers questions; otherwise it is not contacted.
    if settings.answer_llm_provider != "ollama":
        return CheckResult(
            name=OLLAMA,
            status=Status.SKIP,
            detail=f"not used: ANSWER_LLM_PROVIDER is {settings.answer_llm_provider}",
        )
    base_url = settings.ollama_base_url.rstrip("/")
    model = settings.ollama_model
    start = perf_counter()
    try:
        tags = requests.get(f"{base_url}/api/tags", timeout=TIMEOUT_S)
        tags.raise_for_status()
    except requests.RequestException as exc:
        detail = _request_failure(
            OLLAMA, exc, TIMEOUT_S, f"Ollama not running at {base_url}: open the Ollama app"
        )
        return CheckResult(
            name=OLLAMA, status=Status.FAIL, detail=detail, latency_ms=_elapsed_ms(start)
        )

    available = {entry.get("name", "") for entry in tags.json().get("models", [])}
    if not _model_pulled(model, available):
        return CheckResult(
            name=OLLAMA,
            status=Status.FAIL,
            detail=f"model {model} not pulled: run ollama pull {model}",
            latency_ms=_elapsed_ms(start),
        )

    body = {
        "model": model,
        "prompt": "Reply with the single word OK.",
        "stream": False,
        "think": False,
        "options": {"num_predict": 16},
    }
    try:
        response = requests.post(
            f"{base_url}/api/generate", json=body, timeout=OLLAMA_GENERATE_TIMEOUT_S
        )
    except requests.RequestException as exc:
        detail = _request_failure(
            OLLAMA,
            exc,
            OLLAMA_GENERATE_TIMEOUT_S,
            "the model may still be loading, run make check again",
        )
        return CheckResult(
            name=OLLAMA, status=Status.FAIL, detail=detail, latency_ms=_elapsed_ms(start)
        )
    latency = _elapsed_ms(start)

    if response.status_code != 200:
        try:
            error = str(response.json().get("error", ""))
        except ValueError:
            error = ""
        return CheckResult(
            name=OLLAMA,
            status=Status.FAIL,
            detail=f"generate failed (HTTP {response.status_code}) {error}".strip(),
            latency_ms=latency,
        )
    reply = response.json().get("response", "").strip()
    return CheckResult(
        name=OLLAMA,
        status=Status.PASS,
        detail=f"{model} replied {reply[:40]!r}",
        latency_ms=latency,
    )


def _gemini_error_message(response: requests.Response, api_key: str) -> str:
    try:
        error = response.json().get("error", {})
        message = str(error.get("message", "")) if isinstance(error, dict) else ""
    except ValueError:
        return ""
    message = " ".join(message.replace(api_key, "[redacted]").split())
    if len(message) > GEMINI_MESSAGE_MAX_CHARS:
        message = message[: GEMINI_MESSAGE_MAX_CHARS - 3].rstrip() + "..."
    return message


def check_gemini(settings: Settings) -> CheckResult:
    if settings.google_api_key is None:
        if settings.answer_llm_provider == "gemini":
            return _missing(GEMINI, "GOOGLE_API_KEY")
        return CheckResult(name=GEMINI, status=Status.SKIP, detail="GOOGLE_API_KEY not set")
    if not settings.gemini_model:
        return _missing(GEMINI, "GEMINI_MODEL")

    body = {
        "contents": [{"parts": [{"text": "Reply with the single word OK."}]}],
        "generationConfig": {"maxOutputTokens": 16},
    }
    start = perf_counter()
    try:
        response = requests.post(
            f"{GEMINI_API_URL}/{settings.gemini_model}:generateContent",
            headers={"x-goog-api-key": settings.google_api_key.get_secret_value()},
            json=body,
            timeout=TIMEOUT_S,
        )
    except requests.RequestException as exc:
        detail = _request_failure(GEMINI, exc, TIMEOUT_S, "check the internet connection")
        return CheckResult(
            name=GEMINI, status=Status.FAIL, detail=detail, latency_ms=_elapsed_ms(start)
        )
    latency = _elapsed_ms(start)

    hints = {
        400: "check GOOGLE_API_KEY and GEMINI_MODEL in .env",
        403: "API key rejected: check GOOGLE_API_KEY in .env",
        404: f"model {settings.gemini_model} unavailable: check GEMINI_MODEL in .env",
        429: "quota exceeded: wait and retry, or check the API plan",
    }
    if response.status_code != 200:
        hint = hints.get(response.status_code, "retry later")
        message = _gemini_error_message(response, settings.google_api_key.get_secret_value())
        detail = f"HTTP {response.status_code}: {hint}"
        return CheckResult(
            name=GEMINI,
            status=Status.FAIL,
            detail=f"{detail} ({message})" if message else detail,
            latency_ms=latency,
        )
    return CheckResult(
        name=GEMINI,
        status=Status.PASS,
        detail=f"{settings.gemini_model} responded",
        latency_ms=latency,
    )


def check_langsmith(settings: Settings) -> CheckResult:
    if not settings.langsmith_tracing:
        return CheckResult(name=LANGSMITH, status=Status.SKIP, detail="LANGSMITH_TRACING is false")
    if settings.langsmith_api_key is None:
        return _missing(LANGSMITH, "LANGSMITH_API_KEY")

    start = perf_counter()
    try:
        response = requests.get(
            f"{LANGSMITH_API_URL}/sessions",
            headers={"x-api-key": settings.langsmith_api_key.get_secret_value()},
            params={"limit": 1},
            timeout=TIMEOUT_S,
        )
    except requests.RequestException as exc:
        detail = _request_failure(LANGSMITH, exc, TIMEOUT_S, "check the internet connection")
        return CheckResult(
            name=LANGSMITH, status=Status.FAIL, detail=detail, latency_ms=_elapsed_ms(start)
        )
    latency = _elapsed_ms(start)

    if response.status_code in (401, 403):
        detail = "API key rejected: check LANGSMITH_API_KEY in .env"
    elif response.status_code != 200:
        detail = f"HTTP {response.status_code}: retry later"
    else:
        return CheckResult(
            name=LANGSMITH, status=Status.PASS, detail="API key accepted", latency_ms=latency
        )
    return CheckResult(name=LANGSMITH, status=Status.FAIL, detail=detail, latency_ms=latency)


CHECKS: dict[str, Callable[[Settings], CheckResult]] = {
    NEO4J: check_neo4j,
    PINECONE: check_pinecone,
    NCBI: check_ncbi,
    PUBTATOR: check_pubtator,
    OLLAMA: check_ollama,
    GEMINI: check_gemini,
    LANGSMITH: check_langsmith,
}


def run_checks(
    settings: Settings,
    checks: dict[str, Callable[[Settings], CheckResult]] = CHECKS,
) -> list[CheckResult]:
    results = []
    for name, check in checks.items():
        try:
            results.append(check(settings))
        except Exception as exc:
            # Only the exception type is shown: messages from client libraries may
            # include request URLs or headers.
            results.append(
                CheckResult(
                    name=name,
                    status=Status.FAIL,
                    detail=f"unexpected {type(exc).__name__}",
                )
            )
    return results


def required_checks(settings: Settings) -> frozenset[str]:
    """The core services plus the configured answer provider; other checks are informational."""
    return ALWAYS_REQUIRED | {PROVIDER_CHECKS[settings.answer_llm_provider]}


def exit_code(results: list[CheckResult], required: frozenset[str]) -> int:
    failed = any(r.status is Status.FAIL and r.name in required for r in results)
    return 1 if failed else 0


def format_table(results: list[CheckResult]) -> str:
    headers = ("Service", "Status", "Latency", "Detail")
    rows = [
        (
            r.name,
            r.status.value,
            f"{r.latency_ms:.0f} ms" if r.latency_ms is not None else "-",
            r.detail,
        )
        for r in results
    ]
    widths = [max(len(row[i]) for row in (headers, *rows)) for i in range(3)]

    def line(row: tuple[str, ...]) -> str:
        cells = [row[i].ljust(widths[i]) for i in range(3)]
        return "  ".join([*cells, row[3]]).rstrip()

    separator = "  ".join("-" * w for w in [*widths, len(headers[3])])
    return "\n".join([line(headers), separator, *(line(row) for row in rows)])


def main() -> int:
    settings = get_settings()
    results = run_checks(settings)
    print(format_table(results))
    return exit_code(results, required_checks(settings))


if __name__ == "__main__":
    sys.exit(main())
