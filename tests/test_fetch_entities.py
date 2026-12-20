import json
import logging
import os
import re
from pathlib import Path
from typing import Any

import pytest

from ingestion import s03_fetch_entities as s03
from ingestion.pubmed_parser import Paper
from ingestion.pubtator import PubTatorClient
from ingestion.s02_fetch_metadata import write_jsonl


def annotation(identifier: str | None, entity_type: str, text: str, name: str) -> dict[str, Any]:
    return {
        "infons": {"identifier": identifier, "type": entity_type, "name": name},
        "text": text,
        "locations": [],
    }


def document(pmid: str, *, empty: bool = False) -> dict[str, Any]:
    annotations = (
        []
        if empty
        else [
            annotation("MESH:D011085", "Disease", "PCOS", "Polycystic Ovary Syndrome"),
            annotation("MESH:D008687", "Chemical", "metformin", "Metformin"),
            annotation("-", "Chemical", "inositol", ""),
        ]
    )
    relations = (
        []
        if empty
        else [
            {
                "infons": {
                    "type": "Negative_Correlation",
                    "score": "0.9",
                    "role1": {"identifier": "MESH:D008687"},
                    "role2": {"identifier": "MESH:D011085"},
                }
            }
        ]
    )
    return {
        "id": pmid,
        "passages": [{"infons": {"type": "abstract"}, "annotations": annotations}],
        "relations": relations,
    }


class RawResponse:
    def __init__(self, content: bytes) -> None:
        self.status_code = 200
        self.content = content


class FakePubTator:
    """Answers export requests; documents come back sorted by PMID, like the real API."""

    def __init__(
        self,
        *,
        missing: set[str] | None = None,
        empty: set[str] | None = None,
        extra: str | None = None,
        plain_list: bool = False,
    ) -> None:
        self.missing = missing or set()
        self.empty = empty or set()
        self.extra = extra
        self.plain_list = plain_list
        self.requests: list[list[str]] = []

    def get(self, url: str, params: dict[str, Any], timeout: float) -> RawResponse:
        pmids = params["pmids"].split(",")
        self.requests.append(pmids)
        docs = [
            document(pmid, empty=pmid in self.empty)
            for pmid in sorted(pmids, key=int)
            if pmid not in self.missing
        ]
        if self.extra:
            docs.append(document(self.extra))
        payload: Any = docs if self.plain_list else {"PubTator3": docs}
        return RawResponse(json.dumps(payload).encode())

    def close(self) -> None:
        pass


class NoNetwork:
    def get(self, *_: Any, **__: Any) -> RawResponse:
        raise AssertionError("network used")

    def close(self) -> None:
        pass


def make_client(session: Any, **kwargs: Any) -> PubTatorClient:
    return PubTatorClient(session=session, sleep=lambda _: None, **kwargs)


def ids(count: int, start: int = 1) -> list[str]:
    return [str(n) for n in range(start, start + count)]


def make_paper(pmid: str) -> Paper:
    return Paper(
        pmid=pmid,
        title=f"Title {pmid}",
        abstract="Abstract.",
        abstract_sections=[],
        year=2024,
        journal=None,
        doi=None,
        pmcid=None,
        language="eng",
        authors=[],
        mesh=[],
        pub_types=["Journal Article"],
        study_type="Other",
        evidence_weight=0.3,
        tier=3,
        condition="pcos",
    )


# Fetching


def test_fetches_in_batches_of_100_in_order() -> None:
    pmids = ids(250)
    session = FakePubTator()

    results = s03.fetch_entities(make_client(session), pmids, progress=False)

    assert [len(batch) for batch in session.requests] == [100, 100, 50]
    assert [pmid for batch in session.requests for pmid in batch] == pmids
    assert [r.pmid for r in results] == pmids


def test_output_follows_input_order_not_response_order() -> None:
    pmids = ["30", "4", "200"]

    results = s03.fetch_entities(make_client(FakePubTator()), pmids, progress=False)

    assert [r.pmid for r in results] == pmids


@pytest.mark.parametrize("plain_list", [False, True])
def test_entities_relations_and_skipped(plain_list: bool) -> None:
    (result,) = s03.fetch_entities(
        make_client(FakePubTator(plain_list=plain_list)), ["7"], progress=False
    )

    assert result.found is True
    assert [(e.type, e.identifier) for e in result.entities] == [
        ("Disease", "MESH:D011085"),
        ("Chemical", "MESH:D008687"),
    ]
    assert [(r.type, r.entity1, r.entity2, r.score) for r in result.relations] == [
        ("Negative_Correlation", "MESH:D008687", "MESH:D011085", 0.9)
    ]
    assert result.skipped == 1


def test_missing_and_empty_papers(caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.INFO)
    session = FakePubTator(missing={"2", "4"}, empty={"3"}, extra="999")

    results = s03.fetch_entities(make_client(session), ids(5), progress=False)

    by_pmid = {r.pmid: r for r in results}
    assert [r.pmid for r in results] == ids(5)
    assert (by_pmid["2"].found, by_pmid["2"].entities, by_pmid["2"].relations) == (False, [], [])
    assert (by_pmid["3"].found, by_pmid["3"].entities) == (True, [])
    assert by_pmid["1"].entities
    assert "999" not in by_pmid
    assert "PubTator3 returned nothing for 2 papers" in caplog.text
    assert "ignoring PMID 999" in caplog.text


def test_cached_batches_are_reused_with_zero_http_calls(tmp_path: Path) -> None:
    pmids = ids(150)
    first = s03.fetch_entities(
        make_client(FakePubTator(), cache_dir=tmp_path), pmids, progress=False
    )

    client = make_client(NoNetwork(), cache_dir=tmp_path)
    second = s03.fetch_entities(client, pmids, progress=False)

    assert second == first
    assert (client.downloads, client.cache_hits) == (0, 2)


# Command line


@pytest.fixture
def workspace(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setattr(s03, "RAW_DIR", tmp_path / "raw")
    monkeypatch.setattr(s03, "PROCESSED_DIR", tmp_path / "processed")
    monkeypatch.setattr(s03, "CACHE_DIR", tmp_path / "cache")
    write_jsonl(tmp_path / "raw" / "pcos" / "papers.jsonl", [make_paper(p) for p in ids(5)])
    return tmp_path


def use_session(monkeypatch: pytest.MonkeyPatch, session: Any) -> list[tuple[bool, bool]]:
    modes: list[tuple[bool, bool]] = []

    def build_client(refresh: bool = False, offline: bool = False) -> PubTatorClient:
        modes.append((refresh, offline))
        return make_client(session, cache_dir=s03.CACHE_DIR, refresh=refresh, offline=offline)

    monkeypatch.setattr(s03, "build_client", build_client)
    return modes


def output_lines(workspace: Path) -> list[dict[str, Any]]:
    path = workspace / "processed" / "pcos" / "entities.jsonl"
    return [json.loads(line) for line in path.read_text().splitlines()]


def test_main_writes_one_line_per_paper(
    workspace: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    use_session(monkeypatch, FakePubTator(missing={"5"}))

    assert s03.main(["--condition", "pcos"]) == 0

    lines = output_lines(workspace)
    assert [line["pmid"] for line in lines] == ids(5)
    assert set(lines[0]) == {"pmid", "found", "entities", "relations", "skipped"}
    assert lines[4] == {"pmid": "5", "found": False, "entities": [], "relations": [], "skipped": 0}
    assert not list((workspace / "processed" / "pcos").glob("*.tmp"))
    output = capsys.readouterr().out
    assert "not returned           1" in output
    assert "PubTator3 batches: 1 downloaded, 0 from cache" in output


def test_existing_output_is_reused_without_network(
    workspace: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    use_session(monkeypatch, FakePubTator(missing={"5"}))
    s03.main(["--condition", "pcos"])
    capsys.readouterr()
    modes = use_session(monkeypatch, NoNetwork())

    assert s03.main(["--condition", "pcos"]) == 0

    assert modes == []
    output = capsys.readouterr().out
    assert "Using existing" in output
    assert "not returned           1" in output


def test_rebuild_from_cache_makes_no_http_calls(
    workspace: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    use_session(monkeypatch, FakePubTator())
    s03.main(["--condition", "pcos"])
    before = output_lines(workspace)
    (workspace / "processed" / "pcos" / "entities.jsonl").unlink()
    use_session(monkeypatch, NoNetwork())

    assert s03.main(["--condition", "pcos"]) == 0

    assert output_lines(workspace) == before


def test_newer_papers_file_triggers_rebuild_with_cache(
    workspace: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(s03, "BATCH_SIZE", 2)
    use_session(monkeypatch, FakePubTator())
    s03.main(["--condition", "pcos"])
    write_jsonl(
        workspace / "raw" / "pcos" / "papers.jsonl",
        [make_paper(p) for p in ["1", "2", "3", "4", "9"]],
    )
    output = workspace / "processed" / "pcos" / "entities.jsonl"
    stamp = output.stat().st_mtime - 10
    os.utime(output, (stamp, stamp))
    session = FakePubTator()
    modes = use_session(monkeypatch, session)
    capsys.readouterr()

    assert s03.main(["--condition", "pcos"]) == 0

    assert modes == [(False, False)]
    assert session.requests == [["9"]]
    assert [line["pmid"] for line in output_lines(workspace)] == ["1", "2", "3", "4", "9"]
    printed = capsys.readouterr().out
    assert "papers.jsonl has changed" in printed
    assert "PubTator3 batches: 1 downloaded, 2 from cache" in printed


def test_force_fetches_again(workspace: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    use_session(monkeypatch, FakePubTator())
    s03.main(["--condition", "pcos"])
    session = FakePubTator(empty={"1"})
    modes = use_session(monkeypatch, session)

    assert s03.main(["--condition", "pcos", "--force"]) == 0

    assert modes == [(True, False)]
    assert len(session.requests) == 1
    assert output_lines(workspace)[0]["entities"] == []


def test_reparse_works_offline(
    workspace: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    use_session(monkeypatch, FakePubTator(missing={"5"}))
    s03.main(["--condition", "pcos"])
    before = output_lines(workspace)
    modes = use_session(monkeypatch, NoNetwork())
    capsys.readouterr()

    assert s03.main(["--condition", "pcos", "--reparse"]) == 0

    assert modes == [(False, True)]
    assert output_lines(workspace) == before
    assert "PubTator3 batches: 0 downloaded, 1 from cache" in capsys.readouterr().out


def test_reparse_with_real_client_never_touches_network(
    workspace: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def no_network(*_: Any, **__: Any) -> Any:
        raise AssertionError("network used")

    monkeypatch.setattr("requests.Session.get", no_network)

    with pytest.raises(SystemExit, match=re.escape("run without --reparse to download it")):
        s03.main(["--condition", "pcos", "--reparse"])

    assert not (workspace / "processed" / "pcos" / "entities.jsonl").exists()


def test_force_and_reparse_are_exclusive(workspace: Path) -> None:
    with pytest.raises(SystemExit) as info:
        s03.main(["--condition", "pcos", "--force", "--reparse"])

    assert info.value.code == 2


def test_missing_papers_file(workspace: Path) -> None:
    with pytest.raises(SystemExit, match=re.escape("run python -m ingestion.s02_fetch_metadata")):
        s03.main(["--condition", "endo"])


# Summary


def test_summary() -> None:
    session = FakePubTator(missing={str(n) for n in range(20, 33)}, empty={"3"})
    results = s03.fetch_entities(make_client(session), ids(32), progress=False)

    summary = s03.format_summary(results)

    assert "Papers: 32" in summary
    assert "annotated              18" in summary
    assert "returned, no entities  1" in summary
    assert "not returned           13" in summary
    assert "20, 21, 22, 23, 24, 25, 26, 27, 28, 29 and 3 more" in summary
    assert re.search(r"Disease\s+18\s+1\n", summary)
    assert re.search(r"Polycystic Ovary Syndrome\s+MESH:D011085\s+18", summary)
    assert re.search(r"Metformin\s+MESH:D008687\s+18", summary)
    assert "Relations: 18" in summary
    assert re.search(r"Negative_Correlation\s+18", summary)
    assert "Skipped annotations without an identifier: 18" in summary


def test_summary_with_nothing_found() -> None:
    results = s03.fetch_entities(make_client(FakePubTator(missing={"1"})), ["1"], progress=False)

    summary = s03.format_summary(results)

    assert "not returned           1" in summary
    assert "Relations: 0" in summary
