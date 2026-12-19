import json
import logging
import os
import re
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest

from backend.config import Settings, load_evidence_weights
from ingestion import s02_fetch_metadata as s02
from ingestion.ncbi import NcbiClient
from ingestion.s01_search_pubmed import SearchResult, SelectedPmid, write_result

API_KEY = "ncbi-secret-key-123"
WEIGHTS = load_evidence_weights()


def article_xml(pmid: str, *, abstract: bool = True, pub_type: str = "Journal Article") -> str:
    abstract_xml = f"<Abstract><AbstractText>Abstract {pmid}.</AbstractText></Abstract>"
    return (
        f"<PubmedArticle><MedlineCitation><PMID>{pmid}</PMID><Article>"
        "<Journal><JournalIssue><PubDate><Year>2024</Year></PubDate></JournalIssue>"
        "<Title>Test Journal</Title></Journal>"
        f"<ArticleTitle>Title {pmid}</ArticleTitle>{abstract_xml if abstract else ''}"
        f"<PublicationTypeList><PublicationType>{pub_type}</PublicationType>"
        "</PublicationTypeList></Article></MedlineCitation></PubmedArticle>"
    )


def book_xml(pmid: str) -> str:
    return (
        f"<PubmedBookArticle><BookDocument><PMID>{pmid}</PMID></BookDocument></PubmedBookArticle>"
    )


class RawResponse:
    def __init__(self, content: bytes) -> None:
        self.status_code = 200
        self.content = content


class FakeEfetch:
    """Builds an article set for each requested batch of PMIDs."""

    def __init__(
        self,
        *,
        no_abstract: set[str] | None = None,
        books: set[str] | None = None,
        missing: set[str] | None = None,
        extra: str | None = None,
        pub_types: dict[str, str] | None = None,
    ) -> None:
        self.no_abstract = no_abstract or set()
        self.books = books or set()
        self.missing = missing or set()
        self.extra = extra
        self.pub_types = pub_types or {}
        self.requests: list[list[str]] = []

    def post(self, url: str, data: dict[str, Any], timeout: float) -> RawResponse:
        assert url.endswith("/efetch.fcgi")
        ids = data["id"].split(",")
        self.requests.append(ids)
        records = []
        for pmid in ids:
            if pmid in self.missing:
                continue
            if pmid in self.books:
                records.append(book_xml(pmid))
            else:
                records.append(
                    article_xml(
                        pmid,
                        abstract=pmid not in self.no_abstract,
                        pub_type=self.pub_types.get(pmid, "Journal Article"),
                    )
                )
        if self.extra:
            records.append(article_xml(self.extra))
        return RawResponse(f"<PubmedArticleSet>{''.join(records)}</PubmedArticleSet>".encode())

    def close(self) -> None:
        pass


class NoNetwork:
    def post(self, *_: Any, **__: Any) -> RawResponse:
        raise AssertionError("network used")

    def close(self) -> None:
        pass


def search_result(pmids: list[str], tier: int = 1) -> SearchResult:
    return SearchResult(
        condition="pcos",
        base_query="q",
        retrieved_at=datetime(2026, 1, 1, tzinfo=UTC),
        total_hits=len(pmids),
        tier_counts={tier: len(pmids)},
        selected_counts={tier: len(pmids)},
        pmids=[SelectedPmid(pmid=pmid, tier=tier) for pmid in pmids],
    )


def make_client(session: Any, cache_dir: Path | None = None, refresh: bool = False) -> NcbiClient:
    return NcbiClient(
        API_KEY,
        "test@example.com",
        session=session,
        cache_dir=cache_dir,
        refresh=refresh,
        sleep=lambda _: None,
    )


def ids(count: int, start: int = 1) -> list[str]:
    return [str(n) for n in range(start, start + count)]


# Batching and outcomes


def test_batches_split_into_groups() -> None:
    assert [len(b) for b in s02.batches(ids(450), 200)] == [200, 200, 50]
    assert s02.batches([], 200) == []


def test_fetches_in_batches_of_200_in_order() -> None:
    pmids = ids(450)
    session = FakeEfetch()

    outcome = s02.fetch_papers(make_client(session), search_result(pmids), WEIGHTS, progress=False)

    assert [len(batch) for batch in session.requests] == [200, 200, 50]
    assert [pmid for batch in session.requests for pmid in batch] == pmids
    assert [paper.pmid for paper in outcome.papers] == pmids


def test_output_follows_pmids_order_not_response_order() -> None:
    pmids = ["30", "10", "20"]

    class Reversed(FakeEfetch):
        def post(self, url: str, data: dict[str, Any], timeout: float) -> RawResponse:
            data = {**data, "id": ",".join(reversed(data["id"].split(",")))}
            return super().post(url, data, timeout)

    outcome = s02.fetch_papers(
        make_client(Reversed()), search_result(pmids), WEIGHTS, progress=False
    )

    assert [paper.pmid for paper in outcome.papers] == pmids


def test_exclusions_and_missing_pmids(caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.INFO)
    session = FakeEfetch(no_abstract={"2"}, books={"3"}, missing={"4", "5"}, extra="999")

    outcome = s02.fetch_papers(
        make_client(session), search_result(ids(6), tier=2), WEIGHTS, progress=False
    )

    assert [paper.pmid for paper in outcome.papers] == ["1", "6"]
    assert [(e.pmid, e.tier, e.reason) for e in outcome.excluded] == [
        ("2", 2, "no_abstract"),
        ("3", 2, "book_article"),
    ]
    assert outcome.missing == ["4", "5"]
    assert "2 requested PMIDs were not returned" in caplog.text
    assert "ignoring PMID 999" in caplog.text


def test_papers_carry_tier_condition_and_study_type() -> None:
    session = FakeEfetch(pub_types={"1": "Meta-Analysis"})

    outcome = s02.fetch_papers(
        make_client(session), search_result(["1", "2"], tier=1), WEIGHTS, progress=False
    )

    first, second = outcome.papers
    assert (first.tier, first.condition, first.study_type, first.evidence_weight) == (
        1,
        "pcos",
        "Meta-Analysis",
        1.0,
    )
    assert second.study_type == "Other"


def test_cached_batches_are_reused_with_zero_http_calls(tmp_path: Path) -> None:
    search = search_result(ids(250))
    first = s02.fetch_papers(
        make_client(FakeEfetch(), cache_dir=tmp_path), search, WEIGHTS, progress=False
    )

    second = s02.fetch_papers(
        make_client(NoNetwork(), cache_dir=tmp_path), search, WEIGHTS, progress=False
    )

    assert second == first
    assert len(list((tmp_path / "efetch").glob("*.xml"))) == 2


# Command line


@pytest.fixture
def workspace(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setattr(s02, "RAW_DIR", tmp_path / "raw")
    monkeypatch.setattr(s02, "CACHE_DIR", tmp_path / "cache")
    monkeypatch.setattr(
        s02,
        "get_settings",
        lambda: Settings(_env_file=None, ncbi_api_key=API_KEY, ncbi_email="test@example.com"),
    )
    write_result(search_result(ids(5)), tmp_path / "raw" / "pcos" / "pmids.json")
    return tmp_path


def use_session(monkeypatch: pytest.MonkeyPatch, session: Any) -> list[bool]:
    refresh_flags: list[bool] = []

    def build_client(api_key: str, email: str, refresh: bool) -> NcbiClient:
        refresh_flags.append(refresh)
        return make_client(session, cache_dir=s02.CACHE_DIR, refresh=refresh)

    monkeypatch.setattr(s02, "build_client", build_client)
    return refresh_flags


def read_lines(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text().splitlines()]


def test_main_writes_papers_and_excluded(
    workspace: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    use_session(monkeypatch, FakeEfetch(no_abstract={"2"}, missing={"5"}))

    assert s02.main(["--condition", "pcos"]) == 0

    directory = workspace / "raw" / "pcos"
    papers = read_lines(directory / "papers.jsonl")
    assert [p["pmid"] for p in papers] == ["1", "3", "4"]
    assert papers[0]["condition"] == "pcos"
    assert papers[0]["abstract"] == "Abstract 1."
    assert read_lines(directory / "excluded.jsonl") == [
        {"pmid": "2", "tier": 1, "reason": "no_abstract"}
    ]
    assert not list(directory.glob("*.tmp"))
    output = capsys.readouterr().out
    assert "Papers written: 3" in output
    assert "no_abstract  1" in output
    assert "Missing from PubMed: 1" in output
    assert "Saved 3 papers" in output


def test_existing_output_is_reused_without_network(
    workspace: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    use_session(monkeypatch, FakeEfetch(no_abstract={"2"}, missing={"5"}))
    s02.main(["--condition", "pcos"])
    capsys.readouterr()

    def no_network(*_: Any, **__: Any) -> Any:
        raise AssertionError("network used")

    monkeypatch.setattr(s02, "build_client", no_network)
    monkeypatch.setattr(s02, "get_settings", no_network)

    assert s02.main(["--condition", "pcos"]) == 0

    output = capsys.readouterr().out
    assert "Using existing" in output
    assert "Papers written: 3" in output
    assert "Missing from PubMed: 1" in output


def test_rebuild_from_cache_makes_no_http_calls(
    workspace: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    use_session(monkeypatch, FakeEfetch())
    s02.main(["--condition", "pcos"])
    papers_path = workspace / "raw" / "pcos" / "papers.jsonl"
    before = papers_path.read_text()
    papers_path.unlink()
    use_session(monkeypatch, NoNetwork())

    assert s02.main(["--condition", "pcos"]) == 0

    assert papers_path.read_text() == before


def test_force_fetches_again(workspace: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    use_session(monkeypatch, FakeEfetch())
    s02.main(["--condition", "pcos"])
    session = FakeEfetch(no_abstract={"1"})
    refresh_flags = use_session(monkeypatch, session)

    assert s02.main(["--condition", "pcos", "--force"]) == 0

    assert refresh_flags == [True]
    assert len(session.requests) == 1
    papers = read_lines(workspace / "raw" / "pcos" / "papers.jsonl")
    assert [p["pmid"] for p in papers] == ["2", "3", "4", "5"]


def forbid_network(monkeypatch: pytest.MonkeyPatch) -> None:
    def no_network(*_: Any, **__: Any) -> Any:
        raise AssertionError("network used")

    monkeypatch.setattr(s02, "build_client", no_network)
    monkeypatch.setattr(s02, "get_settings", no_network)
    monkeypatch.setattr("requests.Session.post", no_network)


def test_reparse_rebuilds_from_cache_without_network(
    workspace: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    use_session(monkeypatch, FakeEfetch(no_abstract={"2"}))
    s02.main(["--condition", "pcos"])
    papers_path = workspace / "raw" / "pcos" / "papers.jsonl"
    before = papers_path.read_text()
    papers_path.write_text("stale\n")
    capsys.readouterr()
    forbid_network(monkeypatch)

    assert s02.main(["--condition", "pcos", "--reparse"]) == 0

    assert papers_path.read_text() == before
    assert read_lines(workspace / "raw" / "pcos" / "excluded.jsonl") == [
        {"pmid": "2", "tier": 1, "reason": "no_abstract"}
    ]
    assert "Rebuilt 4 papers from cache" in capsys.readouterr().out


def test_reparse_fails_cleanly_when_a_batch_is_not_cached(
    workspace: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    forbid_network(monkeypatch)

    with pytest.raises(SystemExit, match="run without --reparse to download it"):
        s02.main(["--condition", "pcos", "--reparse"])

    assert not (workspace / "raw" / "pcos" / "papers.jsonl").exists()


def test_force_and_reparse_are_exclusive(workspace: Path) -> None:
    with pytest.raises(SystemExit) as info:
        s02.main(["--condition", "pcos", "--force", "--reparse"])

    assert info.value.code == 2


def test_changed_pmids_file_triggers_rebuild_with_cache(
    workspace: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(s02, "BATCH_SIZE", 2)
    use_session(monkeypatch, FakeEfetch())
    s02.main(["--condition", "pcos"])
    directory = workspace / "raw" / "pcos"
    write_result(search_result(["1", "2", "3", "4", "9"]), directory / "pmids.json")
    papers_path = directory / "papers.jsonl"
    stamp = papers_path.stat().st_mtime - 10
    os.utime(papers_path, (stamp, stamp))
    session = FakeEfetch()
    refresh_flags = use_session(monkeypatch, session)
    capsys.readouterr()

    assert s02.main(["--condition", "pcos"]) == 0

    assert refresh_flags == [False]
    assert session.requests == [["9"]]
    assert [p["pmid"] for p in read_lines(papers_path)] == ["1", "2", "3", "4", "9"]
    output = capsys.readouterr().out
    assert "pmids.json has changed" in output
    assert "efetch batches: 1 downloaded, 2 from cache" in output


def test_unchanged_pmids_file_is_not_rebuilt(
    workspace: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    use_session(monkeypatch, FakeEfetch())
    s02.main(["--condition", "pcos"])
    forbid_network(monkeypatch)
    capsys.readouterr()

    assert s02.main(["--condition", "pcos"]) == 0

    assert "Using existing" in capsys.readouterr().out


def test_missing_pmids_file(workspace: Path) -> None:
    with pytest.raises(SystemExit, match=re.escape("run python -m ingestion.s01_search_pubmed")):
        s02.main(["--condition", "endo"])


def test_missing_api_key(workspace: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("NCBI_API_KEY", raising=False)
    monkeypatch.setattr(
        s02, "get_settings", lambda: Settings(_env_file=None, ncbi_email="test@example.com")
    )

    with pytest.raises(SystemExit, match=re.escape("set NCBI_API_KEY in .env")):
        s02.main(["--condition", "pcos"])


def test_api_key_never_in_output_logs_or_files(
    workspace: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.DEBUG)
    use_session(monkeypatch, FakeEfetch(books={"1"}, missing={"2"}))

    s02.main(["--condition", "pcos"])

    captured = capsys.readouterr()
    assert API_KEY not in captured.out + captured.err + caplog.text
    for path in workspace.rglob("*"):
        if path.is_file():
            assert API_KEY.encode() not in path.read_bytes()
            assert API_KEY not in path.name


# Summary


def test_summary_counts_and_shares() -> None:
    session = FakeEfetch(
        pub_types={"1": "Meta-Analysis", "2": "Meta-Analysis", "3": "Review"},
        no_abstract={"5"},
        missing={str(n) for n in range(20, 33)},
    )
    outcome = s02.fetch_papers(
        make_client(session), search_result(ids(32)), WEIGHTS, progress=False
    )

    summary = s02.format_summary(outcome, WEIGHTS)

    assert "Papers written: 18" in summary
    assert "Excluded: 1" in summary
    assert "Missing from PubMed: 13" in summary
    assert "20, 21, 22, 23, 24, 25, 26, 27, 28, 29 and 3 more" in summary
    lines = summary.splitlines()
    study_types = lines[lines.index("By study type:") + 1 : lines.index("By year:")]
    assert [line.split()[0] for line in study_types] == ["Meta-Analysis", "Review", "Other"]
    assert "2024  18" in summary
    assert "Structured abstracts: 0 of 18 (0.0%)" in summary
    assert "With a PMCID: 0 of 18 (0.0%)" in summary


def test_summary_with_no_papers() -> None:
    summary = s02.format_summary(s02.FetchOutcome(papers=[], excluded=[], missing=[]), WEIGHTS)

    assert "Papers written: 0" in summary
    assert "Structured abstracts: 0 of 0" in summary
