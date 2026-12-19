import json
import logging
import re
from collections import Counter
from pathlib import Path
from typing import Any

import pytest

from backend.config import Condition, Settings
from ingestion import s01_search_pubmed as s01
from ingestion.ncbi import MAX_ESEARCH_RESULTS, NcbiClient

API_KEY = "ncbi-secret-key-123"
CONDITION_QUERY = '"polycystic ovary syndrome"[MeSH] AND 2015:2026[dp]'
YEARS = list(range(2026, 2014, -1))
BASE = s01.build_base_query(CONDITION_QUERY)
TIERS = s01.build_tier_queries(BASE)
YEAR_RANGE = re.compile(r"^\((?P<query>.*)\) AND \((?P<first>\d{4}):(?P<last>\d{4})\[dp\]\)$")


class FakeResponse:
    def __init__(self, payload: dict[str, Any]) -> None:
        self.status_code = 200
        self._payload = payload
        self.content = json.dumps(payload).encode()

    def json(self) -> dict[str, Any]:
        return self._payload


class FakePubMed:
    """Answers esearch POSTs from fixed result lists of (pmid, year), newest first."""

    def __init__(self, results: dict[str, list[tuple[str, int]]]) -> None:
        self.results = results
        self.requests: list[dict[str, Any]] = []

    def post(self, url: str, data: dict[str, Any], timeout: float) -> FakeResponse:
        self.requests.append(data)
        term = data["term"]
        first, last = 0, 9999
        if match := YEAR_RANGE.match(term):
            term = match["query"]
            first, last = int(match["first"]), int(match["last"])
        records = [pmid for pmid, year in self.results.get(term, []) if first <= year <= last]
        start, size = int(data["retstart"]), int(data["retmax"])
        assert start + size <= MAX_ESEARCH_RESULTS
        idlist = records[start : start + size]
        return FakeResponse({"esearchresult": {"count": str(len(records)), "idlist": idlist}})

    def close(self) -> None:
        pass

    def page_requests(self, term: str) -> list[dict[str, Any]]:
        return [r for r in self.requests if r["term"] == term and int(r["retmax"]) > 0]


def records(*pmids: str, year: int = 2024) -> list[tuple[str, int]]:
    return [(pmid, year) for pmid in pmids]


def make_client(pubmed: FakePubMed, cache_dir: Path | None = None, **kwargs: Any) -> NcbiClient:
    return NcbiClient(
        API_KEY,
        "test@example.com",
        session=pubmed,  # type: ignore[arg-type]
        cache_dir=cache_dir,
        sleep=lambda _: None,
        **kwargs,
    )


# Queries


def test_base_query_excludes_retractions() -> None:
    query = s01.build_base_query("pcos[tiab]")

    assert query == '(pcos[tiab]) NOT "retracted publication"[pt]'


def test_tier_queries() -> None:
    assert TIERS[1] == f"({BASE}) AND (meta-analysis[pt] OR systematic review[pt])"
    assert TIERS[2] == f"({BASE}) AND randomized controlled trial[pt]"
    assert TIERS[3].startswith(
        f"({BASE}) NOT ((meta-analysis[pt] OR systematic review[pt]) "
        "OR randomized controlled trial[pt])"
    )
    for publication_type in ("editorial", "comment", "letter", "news", '"published erratum"'):
        assert f"{publication_type}[pt]" in TIERS[3]


# Selection


def test_tiers_in_order_with_duplicates_kept_in_highest_tier() -> None:
    pubmed = FakePubMed(
        {
            TIERS[1]: records("a", "b"),
            TIERS[2]: records("b", "c"),
            TIERS[3]: records("c", "d", "e"),
        }
    )

    counts, selected = s01.select_pmids(make_client(pubmed), TIERS, max_papers=10, years=YEARS)

    assert counts == {1: 2, 2: 2, 3: 3}
    assert [(s.pmid, s.tier) for s in selected] == [
        ("a", 1),
        ("b", 1),
        ("c", 2),
        ("d", 3),
        ("e", 3),
    ]


def test_caps_at_max_papers_filling_from_tier_three() -> None:
    pubmed = FakePubMed(
        {
            TIERS[1]: records("a"),
            TIERS[2]: records("b"),
            TIERS[3]: records("c", "d", "e", "f"),
        }
    )

    counts, selected = s01.select_pmids(make_client(pubmed), TIERS, max_papers=4, years=YEARS)

    assert [s.pmid for s in selected] == ["a", "b", "c", "d"]
    assert counts[3] == 4


def test_cap_reached_early_skips_later_tier_pages() -> None:
    pubmed = FakePubMed(
        {
            TIERS[1]: records("a", "b", "c"),
            TIERS[2]: records("d"),
            TIERS[3]: records("e"),
        }
    )

    counts, selected = s01.select_pmids(make_client(pubmed), TIERS, max_papers=2, years=YEARS)

    assert [(s.pmid, s.tier) for s in selected] == [("a", 1), ("b", 1)]
    assert counts == {1: 3, 2: 1, 3: 1}
    assert pubmed.page_requests(TIERS[2]) == []
    assert pubmed.page_requests(TIERS[3]) == []


def test_pages_through_large_tiers(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(s01, "PAGE_SIZE", 2)
    pubmed = FakePubMed({TIERS[1]: records("a", "b", "c", "d", "e")})

    _, selected = s01.select_pmids(make_client(pubmed), {1: TIERS[1]}, max_papers=10, years=YEARS)

    assert [s.pmid for s in selected] == ["a", "b", "c", "d", "e"]
    assert [int(r["retstart"]) for r in pubmed.page_requests(TIERS[1])] == [0, 2, 4]


def test_requests_sort_newest_first() -> None:
    pubmed = FakePubMed({TIERS[1]: records("a")})

    s01.select_pmids(make_client(pubmed), {1: TIERS[1]}, max_papers=1, years=YEARS)

    assert {r["sort"] for r in pubmed.requests} == {"pub_date"}


# Year splitting


def by_year(per_year: int, years: range) -> list[tuple[str, int]]:
    return [(f"{year}-{i}", year) for year in sorted(years, reverse=True) for i in range(per_year)]


def test_splits_by_year_when_tier_exceeds_limit() -> None:
    papers = by_year(1000, range(2015, 2027))
    pubmed = FakePubMed({TIERS[1]: papers})

    counts, selected = s01.select_pmids(
        make_client(pubmed), {1: TIERS[1]}, max_papers=20_000, years=YEARS
    )

    assert counts[1] == 12_000 > MAX_ESEARCH_RESULTS
    assert [s.pmid for s in selected] == [pmid for pmid, _ in papers]
    assert all("[dp]" in r["term"] for r in pubmed.requests[1:])


def test_single_year_over_limit_raises() -> None:
    pubmed = FakePubMed({TIERS[1]: by_year(MAX_ESEARCH_RESULTS + 1, range(2024, 2025))})

    with pytest.raises(s01.SearchError, match="2024 alone has 10,000 hits"):
        s01.select_pmids(make_client(pubmed), {1: TIERS[1]}, max_papers=20_000, years=YEARS)


# Balancing tier 3 across years


def test_query_years_newest_first() -> None:
    assert s01.query_years('"pcos"[MeSH] AND 2015:2026[dp] AND english[la]') == YEARS
    assert s01.query_years("x AND 2024 : 2022[dp]") == [2024, 2023, 2022]


@pytest.mark.parametrize("query", ['"pcos"[MeSH]', "x AND 2015:2020[dp] OR 2022:2024[dp]"])
def test_query_years_requires_one_range(query: str) -> None:
    with pytest.raises(s01.SearchError, match="exactly one publication date range"):
        s01.query_years(query)


@pytest.mark.parametrize(
    ("slots", "capacities", "expected"),
    [
        (9, {2026: 10, 2025: 10, 2024: 10}, {2026: 3, 2025: 3, 2024: 3}),
        (10, {2026: 10, 2025: 10, 2024: 10}, {2026: 4, 2025: 3, 2024: 3}),
        (11, {2026: 10, 2025: 10, 2024: 10}, {2026: 4, 2025: 4, 2024: 3}),
        (30, {2026: 50, 2025: 2, 2024: 50}, {2026: 14, 2025: 2, 2024: 14}),
        (12, {2026: 50, 2025: 1, 2024: 2, 2023: 50}, {2026: 5, 2025: 1, 2024: 2, 2023: 4}),
        (100, {2026: 5, 2025: 7}, {2026: 5, 2025: 7}),
        (0, {2026: 5}, {2026: 0}),
        (5, {2026: 0, 2025: 0}, {2026: 0, 2025: 0}),
    ],
)
def test_allocate_slots(slots: int, capacities: dict[int, int], expected: dict[int, int]) -> None:
    assert s01.allocate_slots(slots, capacities) == expected


def test_tier_three_is_balanced_across_years() -> None:
    pubmed = FakePubMed({TIERS[3]: by_year(50, range(2024, 2027))})

    _, selected = s01.select_pmids(make_client(pubmed), {3: TIERS[3]}, max_papers=30, years=YEARS)

    years = [s.pmid.split("-")[0] for s in selected]
    assert years == ["2026"] * 10 + ["2025"] * 10 + ["2024"] * 10
    assert [s.pmid for s in selected[:3]] == ["2026-0", "2026-1", "2026-2"]


def test_short_years_pass_leftover_slots_to_others() -> None:
    papers = by_year(100, range(2025, 2027)) + by_year(2, range(2024, 2025))
    pubmed = FakePubMed({TIERS[3]: papers})

    _, selected = s01.select_pmids(make_client(pubmed), {3: TIERS[3]}, max_papers=30, years=YEARS)

    counts = Counter(s.pmid.split("-")[0] for s in selected)
    assert counts == {"2026": 14, "2025": 14, "2024": 2}


def test_balancing_refills_slots_lost_to_duplicates() -> None:
    papers = [("dup", 2026), ("dup", 2025), *by_year(10, range(2025, 2027))]
    pubmed = FakePubMed({TIERS[3]: papers})

    _, selected = s01.select_pmids(make_client(pubmed), {3: TIERS[3]}, max_papers=6, years=YEARS)

    pmids = [s.pmid for s in selected]
    assert len(pmids) == len(set(pmids)) == 6
    assert pmids.count("dup") == 1


def test_balancing_skips_papers_from_higher_tiers() -> None:
    pubmed = FakePubMed(
        {
            TIERS[1]: [("a", 2026)],
            TIERS[3]: [("a", 2026), ("b", 2026), ("c", 2025)],
        }
    )

    _, selected = s01.select_pmids(make_client(pubmed), TIERS, max_papers=3, years=YEARS)

    assert [(s.pmid, s.tier) for s in selected] == [("a", 1), ("b", 3), ("c", 3)]


def test_tiers_one_and_two_stay_complete_and_unbalanced() -> None:
    pubmed = FakePubMed(
        {
            TIERS[1]: by_year(5, range(2026, 2027)),
            TIERS[2]: by_year(4, range(2015, 2016)),
            TIERS[3]: by_year(10, range(2015, 2027)),
        }
    )

    _, selected = s01.select_pmids(make_client(pubmed), TIERS, max_papers=21, years=YEARS)

    assert Counter(s.tier for s in selected) == {1: 5, 2: 4, 3: 12}
    tier3_years = Counter(s.pmid.split("-")[0] for s in selected if s.tier == 3)
    assert set(tier3_years.values()) == {1}


def test_balancing_takes_everything_when_slots_exceed_hits() -> None:
    pubmed = FakePubMed({TIERS[3]: by_year(2, range(2025, 2027))})

    _, selected = s01.select_pmids(make_client(pubmed), {3: TIERS[3]}, max_papers=100, years=YEARS)

    assert len(selected) == 4


# Command line


@pytest.fixture
def workspace(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setattr(s01, "RAW_DIR", tmp_path / "raw")
    monkeypatch.setattr(s01, "CACHE_DIR", tmp_path / "cache")
    condition = Condition(name="PCOS", mesh_id="D011085", query=CONDITION_QUERY, max_papers=3)
    monkeypatch.setattr(s01, "load_conditions", lambda: {"pcos": condition})
    monkeypatch.setattr(
        s01,
        "get_settings",
        lambda: Settings(_env_file=None, ncbi_api_key=API_KEY, ncbi_email="test@example.com"),
    )
    return tmp_path


def use_pubmed(monkeypatch: pytest.MonkeyPatch, pubmed: FakePubMed) -> list[bool]:
    refresh_flags: list[bool] = []

    def build_client(api_key: str, email: str, refresh: bool) -> NcbiClient:
        refresh_flags.append(refresh)
        return make_client(pubmed, cache_dir=s01.CACHE_DIR, refresh=refresh)

    monkeypatch.setattr(s01, "build_client", build_client)
    return refresh_flags


def fake_pubmed(tier3: tuple[str, ...] = ("c", "d")) -> FakePubMed:
    return FakePubMed(
        {
            BASE: records("a", "b", *tier3, "x"),
            TIERS[1]: records("a"),
            TIERS[2]: records("b"),
            TIERS[3]: records(*tier3),
        }
    )


def test_main_writes_output(
    workspace: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    use_pubmed(monkeypatch, fake_pubmed())

    assert s01.main(["--condition", "pcos"]) == 0

    data = json.loads((workspace / "raw" / "pcos" / "pmids.json").read_text())
    assert data["condition"] == "pcos"
    assert data["base_query"] == BASE
    assert data["total_hits"] == 5
    assert data["tier_counts"] == {"1": 1, "2": 1, "3": 2}
    assert data["selected_counts"] == {"1": 1, "2": 1, "3": 1}
    assert data["pmids"] == [
        {"pmid": "a", "tier": 1},
        {"pmid": "b", "tier": 2},
        {"pmid": "c", "tier": 3},
    ]
    assert "retrieved_at" in data
    output = capsys.readouterr().out
    assert "Saved 3 PMIDs" in output
    assert "Other research, balanced by year" in output


def test_existing_output_is_reused_without_network(
    workspace: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    use_pubmed(monkeypatch, fake_pubmed())
    s01.main(["--condition", "pcos"])
    before = (workspace / "raw" / "pcos" / "pmids.json").read_text()
    capsys.readouterr()

    def no_network(*_: Any, **__: Any) -> NcbiClient:
        raise AssertionError("network used")

    monkeypatch.setattr(s01, "build_client", no_network)
    monkeypatch.setattr(s01, "get_settings", no_network)

    assert s01.main(["--condition", "pcos"]) == 0

    assert (workspace / "raw" / "pcos" / "pmids.json").read_text() == before
    output = capsys.readouterr().out
    assert "Using existing" in output
    assert "--force" in output


def test_force_searches_again_bypassing_cache(
    workspace: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    use_pubmed(monkeypatch, fake_pubmed())
    s01.main(["--condition", "pcos"])
    updated = fake_pubmed(tier3=("new", "c"))
    refresh_flags = use_pubmed(monkeypatch, updated)

    assert s01.main(["--condition", "pcos", "--force"]) == 0

    assert refresh_flags == [True]
    assert updated.requests
    data = json.loads((workspace / "raw" / "pcos" / "pmids.json").read_text())
    assert data["pmids"][-1] == {"pmid": "new", "tier": 3}


@pytest.mark.parametrize(
    ("settings", "message"),
    [
        ({"ncbi_email": "test@example.com"}, "set NCBI_API_KEY in .env"),
        ({"ncbi_api_key": API_KEY}, "set NCBI_EMAIL in .env"),
        ({}, "set NCBI_API_KEY and NCBI_EMAIL in .env"),
    ],
)
def test_missing_credentials_give_clear_error(
    workspace: Path,
    monkeypatch: pytest.MonkeyPatch,
    settings: dict[str, str],
    message: str,
) -> None:
    for key in ("NCBI_API_KEY", "NCBI_EMAIL"):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setattr(s01, "get_settings", lambda: Settings(_env_file=None, **settings))
    refresh_flags = use_pubmed(monkeypatch, fake_pubmed())

    with pytest.raises(SystemExit) as info:
        s01.main(["--condition", "pcos"])

    assert str(info.value) == message
    assert refresh_flags == []
    assert not (workspace / "raw" / "pcos" / "pmids.json").exists()


def test_unknown_condition(workspace: Path) -> None:
    with pytest.raises(SystemExit, match="unknown condition 'endo'; available: pcos"):
        s01.main(["--condition", "endo"])


def test_api_key_never_in_output_logs_or_files(
    workspace: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.DEBUG)
    use_pubmed(monkeypatch, fake_pubmed())

    s01.main(["--condition", "pcos"])

    captured = capsys.readouterr()
    assert API_KEY not in captured.out + captured.err + caplog.text
    for path in workspace.rglob("*.json"):
        assert API_KEY not in path.read_text()
        assert API_KEY not in path.name


def test_summary_table_aligns_columns() -> None:
    result = s01.SearchResult(
        condition="pcos",
        base_query=BASE,
        retrieved_at="2026-01-02T03:04:05Z",
        total_hits=10_418,
        tier_counts={1: 939, 2: 583, 3: 8_867},
        selected_counts={1: 939, 2: 583, 3: 1_478},
        pmids=[],
    )

    lines = s01.format_summary(result).splitlines()

    assert lines[0].startswith("Condition: pcos")
    assert lines[1].split()[:2] == ["Tier", "Description"]
    hits_end = lines[1].index("Hits") + len("Hits")
    assert all(
        line[:hits_end].endswith(value)
        for line, value in zip(lines[3:6], ("939", "583", "8,867"), strict=True)
    )
    assert "10,418" in lines[-1]
