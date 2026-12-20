import json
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

PUBTATOR_EXPORT_URL = (
    "https://www.ncbi.nlm.nih.gov/research/pubtator3-api/publications/export/biocjson"
)
EXPORT_ENDPOINT = "biocjson"
MAX_PMIDS_PER_REQUEST = 100
REQUESTS_PER_SECOND = 3


class PubTatorError(ClientError):
    """A request to PubTator3 failed."""


class TransientPubTatorError(PubTatorError, TransientClientError):
    """A PubTator3 failure worth retrying."""


class PubTatorClient(CachedHttpClient):
    error_class = PubTatorError
    transient_error_class = TransientPubTatorError

    def __init__(
        self,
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
        super().__init__(
            requests_per_second=REQUESTS_PER_SECOND,
            cache_dir=cache_dir,
            refresh=refresh,
            offline=offline,
            session=session,
            timeout=timeout,
            max_attempts=max_attempts,
            clock=clock,
            sleep=sleep,
        )

    def export(self, pmids: Sequence[str]) -> bytes:
        """Return the raw BioC JSON export for up to 100 PMIDs."""
        if not 1 <= len(pmids) <= MAX_PMIDS_PER_REQUEST:
            raise ValueError(
                f"PubTator3 export takes 1 to {MAX_PMIDS_PER_REQUEST} PMIDs, got {len(pmids)}"
            )
        params: Params = {"pmids": ",".join(pmids)}
        return self._call(EXPORT_ENDPOINT, params, ".json", self._decode)

    def _decode(self, content: bytes) -> bytes:
        try:
            json.loads(content)
        except ValueError:
            raise PubTatorError(f"{EXPORT_ENDPOINT}: response is not JSON") from None
        return content

    def _send(self, endpoint: str, params: Params) -> bytes:
        return self._request("get", PUBTATOR_EXPORT_URL, endpoint, params=params)

    def _error_detail(self, response: requests.Response) -> str:
        # PubTator3 explains a rejected request as a JSON list of messages.
        try:
            payload = response.json()
        except ValueError:
            return ""
        if isinstance(payload, list) and payload:
            return f" ({'; '.join(str(item) for item in payload)})"
        return super()._error_detail(response)
