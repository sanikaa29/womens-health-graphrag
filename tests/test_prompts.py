from pathlib import Path

import pytest

from backend.prompts.loader import load_prompt


def test_loads_the_answer_prompt() -> None:
    prompt = load_prompt("answer", "v1")

    assert (prompt.name, prompt.version, prompt.id) == ("answer", "v1", "answer_v1")
    assert "[PMID:12345678]" in prompt.text
    assert "The sources do not answer this question." in prompt.text
    assert "at most 250 words" in prompt.text
    assert "150" not in prompt.text
    assert "Never give your own recommendation or conclusion" in prompt.text
    assert "Cite by PMID, never by source number." in " ".join(prompt.text.split())


def test_graph_answer_prompt_keeps_the_citation_rules_and_adds_grades() -> None:
    answer = " ".join(load_prompt("answer", "v1").text.split())
    graph = load_prompt("answer_graph", "v1")
    text = " ".join(graph.text.split())

    assert graph.id == "answer_graph_v1"
    for rule in (
        "Cite only tags that appear in the evidence. Never invent or alter a PMID.",
        "The sources do not answer this question.",
        "at most 250 words",
        "Never give your own recommendation or conclusion",
    ):
        assert rule in text
    assert "[PMID:12345678][PMID:23456789]" in answer
    assert "[PMID:12345678][PMID:23456789]" in text
    assert "state its grade exactly as given" in text
    assert "Never raise, lower or reinterpret a grade" in text
    assert "A sentence that states a grade ends with the tags of all of that finding's papers" in (
        text
    )
    assert "present both sides, naming each side's study type" in text
    assert "Never state a finding the evidence does not contain" in text
    assert "Grades come from the evidence graph, never from a paper." in text
    assert "never write that a paper or review graded it" in text


def test_loads_the_claim_extraction_prompt() -> None:
    prompt = load_prompt("extract_claims", "v1")
    text = " ".join(prompt.text.split())

    assert prompt.id == "extract_claims_v1"
    assert '{"claims": []}' in text
    assert "copied character for character" in text
    assert "Do not extract background, aims, hypotheses, methods" in text
    assert (
        '"no_difference" when the text reports no difference or no significant difference' in text
    )
    assert "null when the text does not state significance" in text


def test_v2_claim_prompt_forbids_rebuilt_quotes() -> None:
    v1 = load_prompt("extract_claims", "v1").text
    v2 = load_prompt("extract_claims", "v2").text
    text = " ".join(v2.split())

    assert "each claim may quote the whole sentence or the exact part covering the list" in text
    assert "Never use '...', never rebuild, reorder or shorten the text" in text
    assert "copy capitalisation exactly" in text
    assert "never rebuild" not in v1


def test_versions_live_side_by_side(tmp_path: Path) -> None:
    (tmp_path / "answer_v1.md").write_text("first\n", encoding="utf-8")
    (tmp_path / "answer_v2.md").write_text("second\n", encoding="utf-8")

    assert load_prompt("answer", "v2", tmp_path).text == "second"


def test_unknown_version_lists_the_available_ones(tmp_path: Path) -> None:
    (tmp_path / "answer_v1.md").write_text("first", encoding="utf-8")
    with pytest.raises(ValueError, match="no version v9; available: v1"):
        load_prompt("answer", "v9", tmp_path)


@pytest.mark.parametrize(("name", "version"), [("../secret", "v1"), ("answer", "1"), ("A", "v1")])
def test_invalid_names_are_refused(name: str, version: str) -> None:
    with pytest.raises(ValueError, match="invalid prompt"):
        load_prompt(name, version)
