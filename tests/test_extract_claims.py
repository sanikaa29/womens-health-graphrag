from collections import Counter
from collections.abc import Callable, Iterator
from pathlib import Path

import pytest

import ingestion.s06_extract_claims as s06
from backend.claims.extractor import ClaimExtractor
from backend.config import Settings
from backend.llm import DailyQuotaError, LLMError, RateLimitError
from backend.prompts.loader import Prompt
from backend.retrieval.chunk_store import STORE_FILENAME, ChunkStore, build_store
from ingestion.s06_extract_claims import (
    DEFAULT_RATE_LIMIT_WAIT,
    MAX_RATE_LIMIT_WAITS,
    ClaimFiles,
    choose_papers,
    format_summary,
    run_extraction,
    stratified_sample,
    summarize,
)
from tests.factories import make_entity, make_sentences, make_stored_paper
from tests.fake_llm import FakeLLM, Replies, Truncated, claim_item

PROMPT = Prompt(name="extract_claims", version="v1", text="Extract findings.")
PMIDS = ["1", "2", "3"]
RESULT = "Metformin reduced insulin resistance."


def build(path: Path) -> None:
    types = ["RCT", "RCT", "Other"]
    papers = [make_stored_paper(pmid, study_type=t) for pmid, t in zip(PMIDS, types, strict=True)]
    sentences = [
        s
        for pmid in PMIDS
        for s in make_sentences(pmid, [("METHODS", "Women were randomized."), ("RESULTS", RESULT)])
    ]
    entities = [make_entity("MESH:D008687", ["Metformin"], pmid=pmid) for pmid in PMIDS]
    build_store(
        path,
        papers=papers,
        sentences=sentences,
        chunks=[],
        entities=entities,
        relations=[],
        info={},
    )


@pytest.fixture
def directory(tmp_path: Path) -> Path:
    build(tmp_path / STORE_FILENAME)
    return tmp_path


@pytest.fixture
def store(directory: Path) -> Iterator[ChunkStore]:
    with ChunkStore(directory / STORE_FILENAME) as opened:
        yield opened


def good(pmid: str) -> list[dict[str, object]]:
    return [claim_item(pmid, 1, "Metformin reduced insulin resistance")]


def run(
    llm: FakeLLM,
    store: ChunkStore,
    directory: Path,
    pmids: list[str] = PMIDS,
    sleep: Callable[[float], None] = lambda _: None,
):
    files = ClaimFiles(directory)
    stats = run_extraction(
        ClaimExtractor(llm, PROMPT),
        store,
        files,
        pmids,
        model=llm.model,
        prompt_version=PROMPT.id,
        sleep=sleep,
    )
    return stats, files


def test_extracts_every_paper_and_writes_the_files(store: ChunkStore, directory: Path) -> None:
    llm = FakeLLM({"1": good("1"), "2": [], "3": [*good("3"), claim_item("3", 0, "x")]})

    stats, files = run(llm, store, directory)

    assert (stats.processed, stats.failed, stats.skipped) == (3, 0, 0)
    assert [c.claim_id for c in files.claims()] == ["1:c0", "3:c0"]
    assert [(r.pmid, r.reason) for r in files.rejected()] == [("3", "sentence_not_sent")]
    assert [(r.pmid, r.status, r.claims) for r in files.runs()] == [
        ("1", "ok", 1),
        ("2", "ok", 0),
        ("3", "ok", 1),
    ]


def test_resume_skips_finished_papers(store: ChunkStore, directory: Path) -> None:
    run(FakeLLM({pmid: good(pmid) for pmid in PMIDS}), store, directory)
    again = FakeLLM({pmid: good(pmid) for pmid in PMIDS})

    stats, files = run(again, store, directory)

    assert again.calls == []
    assert (stats.processed, stats.skipped) == (0, 3)
    assert len(files.claims()) == 3


def test_paper_without_claims_counts_as_finished(store: ChunkStore, directory: Path) -> None:
    run(FakeLLM({pmid: [] for pmid in PMIDS}), store, directory)
    again = FakeLLM({pmid: [] for pmid in PMIDS})

    run(again, store, directory)

    assert again.calls == []


def test_another_model_or_prompt_is_not_skipped(store: ChunkStore, directory: Path) -> None:
    run(FakeLLM({pmid: good(pmid) for pmid in PMIDS}), store, directory)
    other = FakeLLM({pmid: good(pmid) for pmid in PMIDS}, model="other-model")

    stats, _ = run(other, store, directory)

    assert stats.processed == 3
    assert len(other.calls) == 3


def test_failed_paper_is_logged_and_retried(
    store: ChunkStore, directory: Path, caplog: pytest.LogCaptureFixture
) -> None:
    llm = FakeLLM({"1": good("1"), "2": LLMError("Gemini returned HTTP 503"), "3": "not json"})

    stats, files = run(llm, store, directory)

    assert (stats.processed, stats.failed) == (1, 2)
    failed = [r for r in files.runs() if r.status == "failed"]
    assert (failed[0].pmid, failed[0].error) == ("2", "Gemini returned HTTP 503")
    assert failed[1].error is not None and "not valid JSON" in failed[1].error
    assert "2 failed: Gemini returned HTTP 503" in caplog.text

    retry = FakeLLM({pmid: good(pmid) for pmid in PMIDS})
    stats, files = run(retry, store, directory)

    assert sorted(call["pmid"] for call in retry.calls) == ["2", "3"]
    assert (stats.processed, stats.failed, stats.skipped) == (2, 0, 1)
    assert sorted(c.pmid for c in files.claims()) == PMIDS


def test_paper_failing_twice_stays_unfinished(store: ChunkStore, directory: Path) -> None:
    llm = FakeLLM({"1": Replies([LLMError("down"), LLMError("down again")])})

    run(llm, store, directory, ["1"])
    stats, files = run(llm, store, directory, ["1"])

    assert stats.failed == 1
    assert [r.status for r in files.runs()] == ["failed", "failed"]
    assert files.finished("fake-model", PROMPT.id) == set()


def test_lines_left_by_an_interrupted_paper_are_removed(store: ChunkStore, directory: Path) -> None:
    _, files = run(FakeLLM({"1": good("1")}), store, directory, ["1"])
    # A paper interrupted after its claims were written but before its run line.
    interrupted = files.claims()[0].model_copy(update={"pmid": "2", "claim_id": "2:c0"})
    with files.claims_path.open("a", encoding="utf-8") as f:
        f.write(interrupted.model_dump_json() + "\n")

    stats, files = run(FakeLLM({"2": good("2")}), store, directory, ["1", "2"])

    assert stats.removed_lines == 1
    assert [c.claim_id for c in files.claims()] == ["1:c0", "2:c0"]


def test_summary(store: ChunkStore, directory: Path) -> None:
    llm = FakeLLM(
        {
            "1": [*good("1"), claim_item("1", 1, "reduced insulin", direction="no_difference")],
            "2": [claim_item("2", 1, "Metformin reduced", subject="exercise")],
            "3": [claim_item("3", 1, "wrong quote")],
        }
    )
    stats, files = run(llm, store, directory)

    summary = summarize(files, PMIDS, "fake-model", PROMPT.id)

    assert (summary.finished, summary.unfinished, summary.claims) == (3, 0, 3)
    assert summary.rejected_by_reason == {"quote_not_in_sentence": 1}
    assert (summary.claims_per_paper_median, summary.claims_per_paper_max) == (1, 2)
    assert summary.directions == {"improves": 2, "no_difference": 1}
    assert summary.subjects_linked == pytest.approx(2 / 3)
    assert summary.outcomes_linked == 0
    assert (summary.input_tokens, summary.output_tokens) == (300, 60)
    text = format_summary(stats, summary)
    assert "Claims rejected: 1 (quote_not_in_sentence 1)" in text
    assert "Linked to an entity: subjects 67%, outcomes 0%" in text


def test_summary_counts_only_the_selected_papers(store: ChunkStore, directory: Path) -> None:
    _, files = run(FakeLLM({pmid: good(pmid) for pmid in PMIDS}), store, directory)

    summary = summarize(files, ["1"], "fake-model", PROMPT.id)

    assert (summary.papers, summary.finished, summary.claims) == (1, 1, 1)


STUDY_TYPES = {
    **{f"m{i:03}": "Meta-Analysis" for i in range(60)},
    **{f"r{i:03}": "RCT" for i in range(30)},
    **{f"o{i:03}": "Other" for i in range(9)},
    "c000": "Case Reports",
}


def test_sample_is_deterministic() -> None:
    first = stratified_sample(STUDY_TYPES, 10, seed=42)

    assert first == stratified_sample(STUDY_TYPES, 10, seed=42)
    assert first != stratified_sample(STUDY_TYPES, 10, seed=7)
    assert len(first) == len(set(first)) == 10


def test_sample_is_stratified_by_study_type() -> None:
    sample = stratified_sample(STUDY_TYPES, 20, seed=42)

    counts = Counter(STUDY_TYPES[pmid] for pmid in sample)
    assert counts == {"Meta-Analysis": 11, "RCT": 6, "Other": 2, "Case Reports": 1}


def test_small_sample_takes_the_largest_study_types() -> None:
    sample = stratified_sample(STUDY_TYPES, 2, seed=1)

    assert sorted(STUDY_TYPES[pmid] for pmid in sample) == ["Meta-Analysis", "RCT"]


def test_sample_larger_than_the_corpus_takes_everything() -> None:
    assert stratified_sample(STUDY_TYPES, 500, seed=1) == sorted(STUDY_TYPES)


def test_choose_papers() -> None:
    types = {"1": "RCT", "2": "RCT", "3": "Other", "4": "Other"}

    assert choose_papers(types, {"1"}, None, None) == ["1", "2", "3", "4"]
    assert choose_papers(types, {"1"}, 2, None) == ["2", "3"]
    assert choose_papers(types, {"1"}, 2, 5) == stratified_sample(types, 2, 5)


def test_choose_papers_follows_the_given_order() -> None:
    types = {"1": "RCT", "2": "RCT", "3": "Other", "4": "Other"}
    order = ["3", "1", "4", "2"]

    assert choose_papers(types, {"1"}, None, None, order) == order
    assert choose_papers(types, {"1"}, 2, None, order) == ["3", "4"]


def test_requested_papers_come_alone_in_the_given_order() -> None:
    types = {"1": "RCT", "2": "RCT", "3": "Other", "4": "Other"}

    assert choose_papers(types, {"1"}, None, None, None, ["4", "1", "4"]) == ["4", "1"]
    with pytest.raises(ValueError, match="not in the chunk store: 9"):
        choose_papers(types, set(), None, None, None, ["3", "9"])


def test_pmids_are_parsed_from_a_comma_separated_list() -> None:
    args = s06.parse_args(["--condition", "pcos", "--pmids", "32920843, 26479460"])
    assert args.pmids == ["32920843", "26479460"]


@pytest.mark.parametrize(
    ("argv", "message"),
    [
        (["--limit", "0"], "at least 1"),
        (["--pmids", "12,abc"], "expected comma-separated PMIDs"),
        (["--pmids", "12", "--limit", "2"], "--pmids cannot be combined"),
        (["--pmids", "12", "--order", "tier"], "--pmids cannot be combined"),
        (["--sample-seed", "4"], "needs --limit"),
        (["--limit", "2", "--sample-seed", "4", "--order", "tier"], "cannot be combined"),
    ],
)
def test_invalid_arguments(
    argv: list[str], message: str, capsys: pytest.CaptureFixture[str]
) -> None:
    with pytest.raises(SystemExit):
        s06.parse_args(["--condition", "pcos", *argv])
    assert message in capsys.readouterr().err


def test_main_runs_a_sample_and_reports_failures(
    directory: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    (directory / "pcos").mkdir()
    (directory / STORE_FILENAME).rename(directory / "pcos" / STORE_FILENAME)
    llm = FakeLLM({"1": good("1"), "2": LLMError("down"), "3": []})
    providers: list[str] = []

    def fake_client(_: object, provider: str) -> FakeLLM:
        providers.append(provider)
        return llm

    monkeypatch.setattr(s06, "PROCESSED_DIR", directory)
    monkeypatch.setattr(s06, "build_client", fake_client)
    monkeypatch.setattr(s06, "get_settings", lambda: Settings(_env_file=None))

    code = s06.main(["--condition", "pcos", "--provider", "ollama", "--limit", "3"])

    assert code == 1
    assert providers == ["ollama"]
    output = capsys.readouterr().out
    assert "This run: 2 papers extracted, 1 failed, 0 already finished" in output
    assert "prompt extract_claims_v2" in output
    runs = ClaimFiles(directory / "pcos").runs()
    assert {run.prompt_version for run in runs} == {"extract_claims_v2"}


def test_main_extracts_requested_papers_and_skips_finished_ones(
    directory: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    (directory / "pcos").mkdir()
    (directory / STORE_FILENAME).rename(directory / "pcos" / STORE_FILENAME)
    llm = FakeLLM({"1": good("1"), "2": [], "3": good("3")})
    monkeypatch.setattr(s06, "PROCESSED_DIR", directory)
    monkeypatch.setattr(s06, "build_client", lambda _settings, _provider: llm)
    monkeypatch.setattr(s06, "get_settings", lambda: Settings(_env_file=None))

    assert s06.main(["--condition", "pcos", "--pmids", "3"]) == 0
    assert s06.main(["--condition", "pcos", "--pmids", "3,1"]) == 0

    assert [call["pmid"] for call in llm.calls] == ["3", "1"]
    output = capsys.readouterr().out
    assert "This run: 1 papers extracted, 0 failed, 1 already finished" in output
    with pytest.raises(SystemExit, match="not in the chunk store: 99"):
        s06.main(["--condition", "pcos", "--pmids", "99"])


def quota_error() -> LLMError:
    return LLMError("Gemini returned HTTP 429: quota exceeded", status_code=429)


def many_papers(path: Path, count: int) -> list[str]:
    pmids = [str(n) for n in range(1, count + 1)]
    build_store(
        path,
        papers=[make_stored_paper(pmid) for pmid in pmids],
        sentences=[s for p in pmids for s in make_sentences(p, [("RESULTS", RESULT)])],
        chunks=[],
        entities=[],
        relations=[],
        info={},
    )
    return pmids


def quote_item(pmid: str) -> list[dict[str, object]]:
    return [claim_item(pmid, 0, "Metformin reduced insulin resistance")]


def test_stops_after_consecutive_quota_errors(tmp_path: Path) -> None:
    pmids = many_papers(tmp_path / STORE_FILENAME, 8)
    replies: dict[str, object] = {"1": quote_item("1")}
    replies.update({pmid: quota_error() for pmid in pmids[1:]})
    llm = FakeLLM(replies)

    with ChunkStore(tmp_path / STORE_FILENAME) as store:
        stats, files = run(llm, store, tmp_path, pmids)

    assert stats.stopped_on_quota
    assert (stats.processed, stats.failed) == (1, 5)
    assert [call["pmid"] for call in llm.calls] == ["1", "2", "3", "4", "5", "6"]
    assert files.finished("fake-model", PROMPT.id) == {"1"}


def test_quota_errors_must_be_consecutive(tmp_path: Path) -> None:
    pmids = many_papers(tmp_path / STORE_FILENAME, 9)
    replies: dict[str, object] = {pmid: quota_error() for pmid in pmids}
    replies["5"] = quote_item("5")
    replies["7"] = LLMError("Gemini returned HTTP 503", status_code=503)

    with ChunkStore(tmp_path / STORE_FILENAME) as store:
        stats, _ = run(FakeLLM(replies), store, tmp_path, pmids)

    assert not stats.stopped_on_quota
    assert (stats.processed, stats.failed) == (1, 8)


def test_rerun_after_a_quota_stop_continues_where_it_stopped(tmp_path: Path) -> None:
    pmids = many_papers(tmp_path / STORE_FILENAME, 7)
    with ChunkStore(tmp_path / STORE_FILENAME) as store:
        run(FakeLLM({pmid: quota_error() for pmid in pmids}), store, tmp_path, pmids)
        later = FakeLLM({pmid: quote_item(pmid) for pmid in pmids})
        stats, files = run(later, store, tmp_path, pmids)

    assert (stats.processed, stats.failed, stats.stopped_on_quota) == (7, 0, False)
    assert files.finished("fake-model", PROMPT.id) == set(pmids)


def test_main_explains_a_quota_stop(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    pmids = many_papers(tmp_path / "pcos" / STORE_FILENAME, 6)
    llm = FakeLLM({pmid: quota_error() for pmid in pmids})
    monkeypatch.setattr(s06, "PROCESSED_DIR", tmp_path)
    monkeypatch.setattr(s06, "build_client", lambda _settings, _provider: llm)
    monkeypatch.setattr(s06, "get_settings", lambda: Settings(_env_file=None))

    code = s06.main(["--condition", "pcos"])

    output = capsys.readouterr().out
    assert code == 1
    assert len(llm.calls) == 5
    assert "quota is exhausted" in output
    assert "re-run later" in output


def rate_limited(retry_after: float | None = 45.0) -> RateLimitError:
    return RateLimitError(
        "Gemini returned HTTP 429: per minute",
        retry_after=retry_after,
        quota_ids=["GenerateRequestsPerMinutePerProjectPerModel-FreeTier"],
    )


def test_a_per_minute_limit_is_waited_out_and_the_paper_retried(tmp_path: Path) -> None:
    pmids = many_papers(tmp_path / STORE_FILENAME, 2)
    replies = {
        "1": Replies([rate_limited(), rate_limited(None), quote_item("1")]),
        "2": quote_item("2"),
    }
    waits: list[float] = []

    with ChunkStore(tmp_path / STORE_FILENAME) as store:
        stats, files = run(FakeLLM(replies), store, tmp_path, pmids, sleep=waits.append)

    assert waits == [45.0, DEFAULT_RATE_LIMIT_WAIT]
    assert (stats.processed, stats.failed, stats.stopped_on_quota) == (2, 0, False)
    assert files.finished("fake-model", PROMPT.id) == {"1", "2"}


def test_a_per_minute_limit_that_persists_fails_the_paper(tmp_path: Path) -> None:
    pmids = many_papers(tmp_path / STORE_FILENAME, 2)
    llm = FakeLLM({"1": rate_limited(), "2": quote_item("2")})
    waits: list[float] = []

    with ChunkStore(tmp_path / STORE_FILENAME) as store:
        stats, _ = run(llm, store, tmp_path, pmids, sleep=waits.append)

    assert len(waits) == MAX_RATE_LIMIT_WAITS
    assert [call["pmid"] for call in llm.calls] == ["1"] * (MAX_RATE_LIMIT_WAITS + 1) + ["2"]
    assert (stats.processed, stats.failed, stats.stopped_on_quota) == (1, 1, False)


def test_a_daily_quota_stops_the_run_at_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    pmids = many_papers(tmp_path / "pcos" / STORE_FILENAME, 4)
    daily = DailyQuotaError(
        "Gemini returned HTTP 429: per day",
        quota_ids=["GenerateRequestsPerDayPerProjectPerModel-FreeTier"],
    )
    llm = FakeLLM({"1": quote_item("1"), "2": daily, "3": quote_item("3"), "4": quote_item("4")})
    monkeypatch.setattr(s06, "PROCESSED_DIR", tmp_path)
    monkeypatch.setattr(s06, "build_client", lambda _settings, _provider: llm)
    monkeypatch.setattr(s06, "get_settings", lambda: Settings(_env_file=None))

    code = s06.main(["--condition", "pcos"])

    assert code == 1
    assert [call["pmid"] for call in llm.calls] == ["1", "2"]
    assert "Stopped on the provider's daily quota" in capsys.readouterr().out
    assert pmids == ["1", "2", "3", "4"]


def test_a_truncated_paper_is_split_retried_and_recorded_as_finished(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    texts = ["Metformin reduced insulin resistance.", "Letrozole raised ovulation."]
    build_store(
        tmp_path / STORE_FILENAME,
        papers=[make_stored_paper("9")],
        sentences=make_sentences("9", [(None, text) for text in texts]),
        chunks=[],
        entities=[],
        relations=[],
        info={},
    )
    llm = FakeLLM(
        {
            "9": Replies(
                [
                    Truncated([]),
                    [claim_item("9", 0, "Metformin reduced insulin resistance")],
                    [claim_item("9", 1, "Letrozole raised ovulation")],
                ]
            )
        }
    )

    with ChunkStore(tmp_path / STORE_FILENAME) as store, caplog.at_level("INFO"):
        stats, files = run(llm, store, tmp_path, pmids=["9"])

    assert (stats.processed, stats.failed) == (1, 0)
    assert len(llm.calls) == 3
    assert [c.claim_id for c in files.claims()] == ["9:c0", "9:c1"]
    assert [(r.pmid, r.status, r.claims) for r in files.runs()] == [("9", "ok", 2)]
    assert "9: split retry" in caplog.text
