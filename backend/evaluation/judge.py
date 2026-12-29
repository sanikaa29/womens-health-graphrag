import asyncio
import logging
from collections import Counter
from collections.abc import Mapping, Sequence
from typing import Any, Protocol, TypeVar

import numpy as np
from pydantic import BaseModel, ValidationError
from ragas.embeddings.base import BaseRagasEmbedding
from ragas.llms.base import InstructorBaseRagasLLM

from backend.config import Settings
from backend.llm import MAX_OUTPUT_TOKENS, LLMClient, LLMError, LLMResult, TransientLLMError
from backend.prompts.loader import Prompt

logger = logging.getLogger(__name__)

Model = TypeVar("Model", bound=BaseModel)

JUDGE_SYSTEM = "Follow the instructions in the user's message. Reply with JSON only."
PARSE_ATTEMPTS = 2
# Metrics whose replies list every statement of an answer with a reason, so they run longest.
STATEMENT_METRICS = ("faithfulness", "answer_correctness")


class JudgeError(Exception):
    pass


class JudgeUnavailableError(Exception):
    """The judge server could not be reached even after the client's retries. Like
    PromptTooLongError it stops the run, so no answer is cached with scores it never got."""


class PromptTooLongError(Exception):
    """Not a JudgeError on purpose: a prompt cut by the context window must stop the run rather
    than be recorded as one failed metric."""

    def __init__(self, metric: str, prompt_tokens: int, num_ctx: int, reason: str) -> None:
        super().__init__(
            f"the {metric} judge prompt {reason} ({prompt_tokens} prompt tokens, num_ctx "
            f"{num_ctx}): raise EVAL_JUDGE_NUM_CTX"
        )
        self.metric = metric
        self.prompt_tokens = prompt_tokens
        self.num_ctx = num_ctx


class Generator(Protocol):
    model: str

    def generate(
        self,
        system: str,
        prompt: str,
        *,
        json_schema: dict[str, Any] | None = None,
        max_output_tokens: int = MAX_OUTPUT_TOKENS,
    ) -> LLMResult: ...


class Encoder(Protocol):
    def encode_queries(self, queries: Sequence[str]) -> np.ndarray: ...


class JudgeCall(BaseModel):
    metric: str
    output_type: str
    output: dict[str, Any]
    latency_ms: float
    input_tokens: int = 0


class CitationVerdict(BaseModel):
    supported: bool
    reason: str


class OllamaJudge(InstructorBaseRagasLLM):
    """A local judge for the Ragas metrics. Every call asks for JSON that follows the metric's
    output model and is recorded under the metric currently being scored."""

    def __init__(
        self,
        client: Generator,
        *,
        num_ctx: int | None = None,
        max_output_tokens: int = MAX_OUTPUT_TOKENS,
        metric_output_tokens: Mapping[str, int] | None = None,
    ) -> None:
        self.client = client
        self.model = client.model
        self.num_ctx = num_ctx
        self.max_output_tokens = max_output_tokens
        self.metric_output_tokens = dict(metric_output_tokens or {})
        self.metric = "unlabelled"
        self.calls: list[JudgeCall] = []

    def output_limit(self) -> int:
        """The reply limit for the metric being scored; the request and the context guard both
        use it, since num_ctx holds the prompt and the reply together."""
        return self.metric_output_tokens.get(self.metric, self.max_output_tokens)

    def generate(self, prompt: str, response_model: type[Model]) -> Model:
        schema = response_model.model_json_schema()
        limit = self.output_limit()
        error: Exception | None = None
        for _ in range(PARSE_ATTEMPTS):
            try:
                result = self.client.generate(
                    JUDGE_SYSTEM, prompt, json_schema=schema, max_output_tokens=limit
                )
            except TransientLLMError as failure:
                raise JudgeUnavailableError(
                    f"the judge is unavailable during {self.metric}: {failure}"
                ) from failure
            except LLMError as failure:
                raise JudgeError(f"judge call failed for {self.metric}: {failure}") from failure
            self._check_context(result.input_tokens, limit)
            # At temperature 0 the same prompt is cut at the same place, so it is not retried.
            if result.truncated:
                raise JudgeError(
                    f"judge reply for {self.metric} was cut off at {limit} output tokens"
                )
            try:
                output = response_model.model_validate_json(result.text)
            except ValidationError as failure:
                error = failure
                continue
            self.calls.append(
                JudgeCall(
                    metric=self.metric,
                    output_type=response_model.__name__,
                    output=output.model_dump(),
                    latency_ms=result.latency_ms,
                    input_tokens=result.input_tokens,
                )
            )
            return output
        raise JudgeError(f"judge returned invalid JSON for {self.metric}: {error}")

    def _check_context(self, prompt_tokens: int, output_limit: int) -> None:
        if self.num_ctx is None:
            return
        # Ollama does not reject a prompt longer than the window: it keeps the last
        # num_ctx // 2 + 2 tokens and reports that count, so the count alone never exceeds it.
        if prompt_tokens == self.num_ctx // 2 + 2:
            reason = "was truncated by Ollama"
        elif prompt_tokens + output_limit >= self.num_ctx:
            reason = "leaves no room for the reply"
        else:
            return
        raise PromptTooLongError(self.metric, prompt_tokens, self.num_ctx, reason)

    async def agenerate(self, prompt: str, response_model: type[Model]) -> Model:
        return await asyncio.to_thread(self.generate, prompt, response_model)

    def calls_for(self, metric: str) -> list[JudgeCall]:
        return [call for call in self.calls if call.metric == metric]

    def call_counts(self) -> Counter[str]:
        return Counter(call.metric for call in self.calls)

    def judge_citation(
        self, prompt: Prompt, claim: str, paper_text: str, sentence: str | None = None
    ) -> CitationVerdict:
        parts = [prompt.text]
        if sentence is not None:
            parts.append(f"Sentence, for context:\n{sentence}")
        parts += [f"Claim:\n{claim}", f"Paper text:\n{paper_text}"]
        return self.generate("\n\n".join(parts), CitationVerdict)


def build_judge(settings: Settings) -> OllamaJudge:
    """The local judge with the evaluation's model, timeout and context window."""
    judge_settings = settings.model_copy(
        update={
            "ollama_model": settings.eval_judge_model,
            "llm_read_timeout": settings.eval_judge_read_timeout,
            "ollama_num_ctx": settings.eval_judge_num_ctx,
        }
    )
    return OllamaJudge(
        LLMClient(judge_settings, provider="ollama"),
        num_ctx=settings.eval_judge_num_ctx,
        max_output_tokens=settings.eval_judge_max_output_tokens,
        metric_output_tokens=dict.fromkeys(
            STATEMENT_METRICS, settings.eval_judge_statement_output_tokens
        ),
    )


class MedCPTEmbeddings(BaseRagasEmbedding):
    """Ragas embeddings from the MedCPT query encoder; the relevancy metric compares
    questions with questions, which is what that encoder was trained on."""

    def __init__(self, encoder: Encoder, name: str) -> None:
        super().__init__()
        self.encoder = encoder
        self.name = name

    def embed_text(self, text: str, **kwargs: Any) -> list[float]:
        return self.embed_texts([text])[0]

    async def aembed_text(self, text: str, **kwargs: Any) -> list[float]:
        return await asyncio.to_thread(self.embed_text, text)

    def embed_texts(self, texts: list[str], **kwargs: Any) -> list[list[float]]:
        return [row.tolist() for row in np.asarray(self.encoder.encode_queries(texts))]

    async def aembed_texts(self, texts: list[str], **kwargs: Any) -> list[list[float]]:
        return await asyncio.to_thread(self.embed_texts, texts)
