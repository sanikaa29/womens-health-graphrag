import json
from collections.abc import Mapping
from typing import Any

from backend.llm import LLMResult


def claim_item(pmid: str, position: int, quote: str, **overrides: Any) -> dict[str, Any]:
    item: dict[str, Any] = {
        "sentence_id": f"{pmid}:s{position}",
        "quote": quote,
        "claim_type": "treatment_effect",
        "subject": "metformin",
        "comparator": "placebo",
        "outcome": "insulin resistance",
        "population": "women with PCOS",
        "direction": "improves",
        "significant": True,
        "effect_size": None,
    }
    item.update(overrides)
    return item


class Replies(list[Any]):
    """Replies for successive calls about one paper; the last one repeats."""


class Truncated(list[Any]):
    """Claim items in a reply that stops at the output limit."""


class FakeLLM:
    """Replies by PMID, read from the first sentence id in the prompt. A reply is a list of
    claim items, raw reply text, or an exception to raise."""

    def __init__(
        self,
        replies: Mapping[str, Any],
        *,
        model: str = "fake-model",
        finish_reason: str = "STOP",
    ) -> None:
        self.model = model
        self.finish_reason = finish_reason
        self.replies = {
            pmid: list(reply) if isinstance(reply, Replies) else [reply]
            for pmid, reply in replies.items()
        }
        self.calls: list[dict[str, Any]] = []

    def generate(
        self,
        system: str,
        prompt: str,
        *,
        json_schema: dict[str, Any] | None = None,
        max_output_tokens: int = 1024,
    ) -> LLMResult:
        pmid = prompt.split("Sentences:\n[", 1)[1].split(":", 1)[0]
        self.calls.append(
            {
                "pmid": pmid,
                "system": system,
                "prompt": prompt,
                "json_schema": json_schema,
                "max_output_tokens": max_output_tokens,
            }
        )
        queue = self.replies[pmid]
        reply = queue.pop(0) if len(queue) > 1 else queue[0]
        if isinstance(reply, Exception):
            raise reply
        text = reply if isinstance(reply, str) else json.dumps({"claims": reply})
        finish_reason = "MAX_TOKENS" if isinstance(reply, Truncated) else self.finish_reason
        return LLMResult(
            text=text,
            input_tokens=100,
            output_tokens=20,
            model=self.model,
            latency_ms=5.0,
            finish_reason=finish_reason,
            cost_usd=0.0,
        )
