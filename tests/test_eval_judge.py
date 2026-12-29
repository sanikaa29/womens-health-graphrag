import asyncio
from typing import Any

import numpy as np
import pytest
from pydantic import BaseModel

from backend.evaluation.judge import (
    CitationVerdict,
    JudgeError,
    JudgeUnavailableError,
    MedCPTEmbeddings,
    OllamaJudge,
    PromptTooLongError,
)
from backend.llm import TransientLLMError
from backend.prompts.loader import load_prompt
from tests.eval_fakes import FakeJudgeClient


class Verdict(BaseModel):
    verdict: int


class FakeEncoder:
    def encode_queries(self, queries: list[str]) -> np.ndarray:
        return np.array([[float(len(q)), 1.0] for q in queries])


def test_the_judge_asks_for_the_output_schema_and_records_each_call() -> None:
    client = FakeJudgeClient([{"verdict": 1}])
    judge = OllamaJudge(client)
    judge.metric = "faithfulness"

    result = asyncio.run(judge.agenerate("Is it supported?", Verdict))

    assert result == Verdict(verdict=1)
    assert [(c.metric, c.output_type, c.output) for c in judge.calls] == [
        ("faithfulness", "Verdict", {"verdict": 1})
    ]
    assert judge.call_counts() == {"faithfulness": 1}


def test_invalid_json_is_retried_once_and_then_fails() -> None:
    judge = OllamaJudge(FakeJudgeClient(["not json", {"verdict": 0}]))
    assert judge.generate("p", Verdict) == Verdict(verdict=0)

    judge = OllamaJudge(FakeJudgeClient(["not json", "still not json"]))
    with pytest.raises(JudgeError, match="invalid JSON"):
        judge.generate("p", Verdict)
    assert judge.calls == []


def test_citation_judgments_use_the_versioned_prompt() -> None:
    client = FakeJudgeClient([{"supported": False, "reason": "not stated"}])
    judge = OllamaJudge(client)

    verdict = judge.judge_citation(
        load_prompt("judge_citation", "v2"),
        "another lowered glucose",
        "PMID 2 (Meta-Analysis, 2021)\nPaper text.",
        sentence="One helped, and another lowered glucose.",
    )

    assert not verdict.supported
    prompt = client.prompts[0]
    assert "Sentence, for context:\nOne helped, and another lowered glucose." in prompt
    assert prompt.index("Claim:\nanother lowered glucose") > prompt.index("Sentence, for context")
    assert "Paper text:\nPMID 2 (Meta-Analysis, 2021)\nPaper text." in prompt


def test_embeddings_come_from_the_query_encoder() -> None:
    embeddings = MedCPTEmbeddings(FakeEncoder(), "qe@1")

    assert embeddings.embed_text("abc") == [3.0, 1.0]
    assert asyncio.run(embeddings.aembed_texts(["a", "ab"])) == [[1.0, 1.0], [2.0, 1.0]]


@pytest.mark.parametrize(
    ("prompt_tokens", "reason"),
    [(6146, "was truncated by Ollama"), (11300, "leaves no room for the reply")],
)
def test_a_prompt_at_the_context_limit_stops_the_judge(prompt_tokens: int, reason: str) -> None:
    judge = OllamaJudge(FakeJudgeClient(input_tokens=prompt_tokens), num_ctx=12288)
    judge.metric = "context_recall"

    with pytest.raises(PromptTooLongError, match=f"context_recall judge prompt {reason}") as error:
        judge.generate("prompt", CitationVerdict)

    assert not isinstance(error.value, JudgeError)
    assert (error.value.prompt_tokens, error.value.num_ctx) == (prompt_tokens, 12288)
    assert judge.calls == []


def test_a_prompt_that_fits_passes_the_guard() -> None:
    judge = OllamaJudge(FakeJudgeClient(input_tokens=9522), num_ctx=12288)

    assert judge.generate("prompt", CitationVerdict).supported
    assert judge.calls[0].input_tokens == 9522


class DownClient(FakeJudgeClient):
    def generate(
        self, system: str, prompt: str, *, json_schema: Any = None, max_output_tokens: int = 0
    ) -> Any:
        raise TransientLLMError("cannot connect to Ollama")


def test_an_unreachable_judge_stops_instead_of_failing_one_metric() -> None:
    judge = OllamaJudge(DownClient())
    judge.metric = "citation_precision"

    with pytest.raises(
        JudgeUnavailableError, match="unavailable during citation_precision"
    ) as error:
        judge.generate("prompt", CitationVerdict)

    assert not isinstance(error.value, JudgeError)


def test_statement_metrics_get_a_longer_reply_and_the_guard_counts_it() -> None:
    client = FakeJudgeClient(input_tokens=10500)
    judge = OllamaJudge(
        client,
        num_ctx=12288,
        max_output_tokens=1024,
        metric_output_tokens={"faithfulness": 2048},
    )
    judge.metric = "citation_precision"
    assert judge.generate("prompt", CitationVerdict).supported

    # 10,500 prompt tokens leave room for 1,024 reply tokens but not for 2,048.
    judge.metric = "faithfulness"
    with pytest.raises(PromptTooLongError, match="leaves no room for the reply"):
        judge.generate("prompt", CitationVerdict)

    assert client.limits == [1024, 2048]


def test_a_cut_off_reply_fails_the_metric_without_a_second_identical_call() -> None:
    client = FakeJudgeClient(['{"verdict": '], finish_reason="length")
    judge = OllamaJudge(client, max_output_tokens=1024)
    judge.metric = "answer_correctness"

    with pytest.raises(JudgeError, match="answer_correctness was cut off at 1024 output tokens"):
        judge.generate("prompt", Verdict)

    assert len(client.prompts) == 1
    assert judge.calls == []
