import json
import re
import time
from collections.abc import Callable, Sequence
from pathlib import Path

import requests

from ingestion.http_client import (
    DEFAULT_MAX_ATTEMPTS,
    DEFAULT_TIMEOUT_S,
    CachedHttpClient,
    ClientError,
    Params,
    TransientClientError,
)
from ingestion.http_client import RateLimiter as RateLimiter

EUTILS_BASE_URL = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils"
TOOL_NAME = "womens-health-graphrag"
MAX_ESEARCH_RESULTS = 9999
MAX_EFETCH_IDS = 200
REQUESTS_PER_SECOND_WITH_KEY = 10
REQUESTS_PER_SECOND_WITHOUT_KEY = 3

EFETCH_ERROR = re.compile(rb"<ERROR>(.*?)</ERROR>", re.DOTALL)


class NcbiError(ClientError):
    """A request to E-utilities failed. Messages never contain URLs or credentials."""


class TransientNcbiError(NcbiError, TransientClientError):
    """A failure worth retrying: HTTP 429, 5xx, a timeout or a dropped connection."""


class NcbiClient(CachedHttpClient):
    error_class = NcbiError
    transient_error_class = TransientNcbiError

    def __init__(
        self,
        api_key: str | None,
        email: str,
        *,
        cache_dir: Path | None = None,
        refresh: bool = False,
        offline: bool = False,
        session: requests.Session | None = None,
        timeout: float = DEFAULT_TIMEOUT_S,
        max_attempts: int = DEFAULT_MAX_ATTEMPTS,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self._api_key = api_key
        self._email = email
        super().__init__(
            requests_per_second=(
                REQUESTS_PER_SECOND_WITH_KEY if api_key else REQUESTS_PER_SECOND_WITHOUT_KEY
            ),
            cache_dir=cache_dir,
            refresh=refresh,
            offline=offline,
            session=session,
            timeout=timeout,
            max_attempts=max_attempts,
            clock=clock,
            sleep=sleep,
        )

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
        params: Params = {
            "db": "pubmed",
            "term": term,
            "retstart": retstart,
            "retmax": retmax,
            "retmode": "json",
        }
        if sort:
            params["sort"] = sort

        return self._call("esearch", params, ".json", self._decode_esearch)

    def efetch(self, pmids: Sequence[str]) -> bytes:
        """Return the PubmedArticleSet XML for up to 200 PMIDs."""
        if not 1 <= len(pmids) <= MAX_EFETCH_IDS:
            raise ValueError(f"efetch takes 1 to {MAX_EFETCH_IDS} PMIDs, got {len(pmids)}")
        params: Params = {"db": "pubmed", "id": ",".join(pmids), "retmode": "xml"}
        return self._call("efetch", params, ".xml", self._decode_efetch)

    def _decode_esearch(self, content: bytes) -> tuple[int, list[str]]:
        try:
            payload = json.loads(content)
        except ValueError:
            raise NcbiError("esearch: response is not JSON") from None
        result = payload.get("esearchresult") if isinstance(payload, dict) else None
        if not isinstance(result, dict):
            raise NcbiError("esearch: response has no esearchresult")
        if "ERROR" in result:
            raise NcbiError(f"esearch rejected the query: {self._redact(str(result['ERROR']))}")
        return int(result["count"]), [str(pmid) for pmid in result.get("idlist", [])]

    def _decode_efetch(self, content: bytes) -> bytes:
        # E-utilities can answer HTTP 200 with an error document instead of articles.
        if match := EFETCH_ERROR.search(content[:2000]):
            message = match.group(1).decode("utf-8", errors="replace").strip()
            raise NcbiError(f"efetch returned an error: {self._redact(message)}")
        return content

    def _send(self, endpoint: str, params: Params) -> bytes:
        # POST keeps the API key in the request body, out of every URL.
        data: Params = {**params, "tool": TOOL_NAME, "email": self._email}
        if self._api_key:
            data["api_key"] = self._api_key
        return self._request("post", f"{EUTILS_BASE_URL}/{endpoint}.fcgi", endpoint, data=data)

    def _redact(self, text: str) -> str:
        return text.replace(self._api_key, "[redacted]") if self._api_key else text
