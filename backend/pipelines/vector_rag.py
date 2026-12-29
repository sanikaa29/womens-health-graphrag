import re
import sqlite3
import threading
import time
import uuid
from collections.abc import Callable, Mapping, Sequence
from contextlib import AbstractContextManager
from typing import NamedTuple, Protocol

from backend.config import Settings
from backend.llm import LLMClient, LLMResult
from backend.pipelines.citations import verify_citations
from backend.pipelines.schemas import (
    PUBMED_URL,
    Citation,
    HealthCheck,
    ModelNames,
    PipelineTimings,
    QueryResponse,
    Usage,
)
from backend.prompts.loader import Prompt, load_prompt
from backend.retrieval.retriever import (
    DEFAULT_TOP_K,
    DEFAULT_TOP_N,
    RetrievalFilters,
    RetrievalResult,
    RetrievedChunk,
    RetrieverError,
    RetrieverModels,
    build_retriever,
)
from backend.retrieval.vector_index import VectorIndexError

ABSTENTION_ANSWER = (
    "The indexed research does not contain enough relevant evidence to answer this question."
)
# The answer prompt tells the model to reply with exactly this when the sources fall short.
LLM_ABSTENTION = "The sources do not answer this question."
TRUNCATED_WARNING = "Answer truncated at the token limit"
RETRIED_WARNING = "The model abstained despite strong evidence and was asked once more"
# Strong evidence for the abstention guard: this many sources this far above the threshold.
STRONG_SOURCES = 3
STRONG_MARGIN = 2.0
# A bracketed ID tag such as [PMID:123], [PMID: 123, 456] or [PMID:1; PMID:2]. Any label ending
# in ID matches, and any body with a digit, so that mislabelled or garbled citations such as
# [DPID:123] or [PMID:2.6479460] are checked rather than left in the answer.
CITATION_GROUP = re.compile(
    r"\s*\[\s*([A-Za-z]{0,4}IDS?)\s*:\s*([^\[\]]*\d[^\[\]]*)\]", re.IGNORECASE
)
_TAG_LABEL = re.compile(r"^[A-Za-z]{0,4}IDS?\s*:\s*", re.IGNORECASE)
SENTENCE_END = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"(])")
# Sentences about the sources themselves ("The sources disagree ...") state no finding.
ABOUT_SOURCES = re.compile(r"\bsources?\b", re.IGNORECASE)
MIN_FACTUAL_WORDS = 6
QUOTE_CHARS = 80


class Retrieval(Protocol):
    models: RetrieverModels
    models_loaded: bool

    def warm_up(self) -> None: ...

    def check_store(self, condition: str) -> int: ...

    def check_index(self, condition: str) -> int: ...

    def close(self) -> None: ...

    def retrieve(
        self,
        question: str,
        condition: str,
        top_k: int = DEFAULT_TOP_K,
        top_n: int = DEFAULT_TOP_N,
        filters: RetrievalFilters | None = None,
        *,
        rerank: bool = True,
    ) -> RetrievalResult: ...


class Generator(Protocol):
    model: str

    def generate(self, system: str, prompt: str) -> LLMResult: ...


def format_sources(chunks: Sequence[RetrievedChunk]) -> str:
    # Each source carries the exact tag to cite it with: given only numbered sources, the model
    # tends to cite the source number as if it were a PMID.
    blocks = []
    for number, chunk in enumerate(chunks, start=1):
        lines = [
            f"Source {number}",
            f"PMID: {chunk.pmid}",
            f"Year: {chunk.year or 'unknown'}",
            f"Study type: {chunk.study_type}",
            f"Journal: {chunk.journal or 'unknown'}",
            f"Title: {chunk.title}",
            f"Text: {chunk.text}",
            f"Cite as: [PMID:{chunk.pmid}]",
        ]
        blocks.append("\n".join(lines))
    return "\n\n".join(blocks)


def build_prompt(question: str, chunks: Sequence[RetrievedChunk]) -> str:
    return f"Question: {question}\n\nSources:\n\n{format_sources(chunks)}"


def check_citations(answer: str, allowed: set[str]) -> tuple[str, list[str], list[str]]:
    """Rewrites every citation as [PMID:n], drops PMIDs outside allowed, and returns the answer,
    the cited PMIDs in order of first appearance and the warnings."""
    cited: list[str] = []
    removed: list[str] = []
    relabelled: list[str] = []

    def rewrite(match: re.Match[str]) -> str:
        label = match.group(1)
        if label.upper() not in ("PMID", "PMIDS") and label not in relabelled:
            relabelled.append(label)
        kept = []
        for token in re.split(r"[,;]", match.group(2)):
            pmid = _TAG_LABEL.sub("", token.strip())
            if pmid in allowed:
                kept.append(pmid)
                if pmid not in cited:
                    cited.append(pmid)
            elif pmid and pmid not in removed:
                removed.append(pmid)
        return " " + "".join(f"[PMID:{pmid}]" for pmid in kept) if kept else ""

    cleaned = CITATION_GROUP.sub(rewrite, answer)
    warnings = [f"Corrected citation label {label} to PMID" for label in relabelled]
    warnings += [
        f"Removed citation to PMID {pmid}, which is not among the sources" for pmid in removed
    ]
    return cleaned, cited, warnings


def uncited_sentences(answer: str) -> list[str]:
    flagged = []
    for paragraph in answer.split("\n"):
        for sentence in SENTENCE_END.split(paragraph.strip()):
            if (
                len(sentence.split()) >= MIN_FACTUAL_WORDS
                and "[PMID:" not in sentence
                and not ABOUT_SOURCES.search(sentence)
            ):
                flagged.append(sentence)
    return flagged


def _quote(sentence: str) -> str:
    return sentence if len(sentence) <= QUOTE_CHARS else sentence[: QUOTE_CHARS - 3] + "..."


def citation_for(chunk: RetrievedChunk) -> Citation:
    return Citation(
        pmid=chunk.pmid,
        title=chunk.title,
        year=chunk.year,
        study_type=chunk.study_type,
        journal=chunk.journal,
        url=PUBMED_URL.format(pmid=chunk.pmid),
    )


class GeneratedAnswer(NamedTuple):
    answer: str
    insufficient: bool
    citations: list[Citation]
    warnings: list[str]
    usage: Usage
    finish_reason: str | None


def abstained() -> GeneratedAnswer:
    return GeneratedAnswer(ABSTENTION_ANSWER, True, [], [], Usage(), None)


def strong_sources(chunks: Sequence[RetrievedChunk], min_score: float) -> bool:
    """Enough sources well above the relevance threshold that an abstention is suspect."""
    floor = min_score + STRONG_MARGIN
    return sum(c.rerank_score is not None and c.rerank_score >= floor for c in chunks) >= (
        STRONG_SOURCES
    )


def retry_note(prompt: Prompt | None, strong: Callable[[], bool]) -> str | None:
    """The retry note when the abstention guard is on and the evidence is strong."""
    return prompt.text if prompt is not None and strong() else None


def abstention_retry_prompt(settings: Settings) -> Prompt | None:
    return load_prompt("abstention_retry", "v1") if settings.abstention_guard else None


def _abstains(text: str) -> bool:
    return text.strip().strip('"') == LLM_ABSTENTION


def generate_answer(
    llm: Generator,
    system: str,
    prompt: str,
    sources: Mapping[str, Citation],
    retry: str | None = None,
) -> GeneratedAnswer:
    """Calls the model and checks its answer: citations outside sources are dropped, and
    sentences without one are flagged. With retry, an abstention is followed by one more call
    with that note added to the prompt."""
    result = llm.generate(system, prompt)
    usage = Usage(
        input_tokens=result.input_tokens,
        output_tokens=result.output_tokens,
        cost_usd=result.cost_usd,
    )
    warnings = []
    if retry is not None and _abstains(result.text):
        result = llm.generate(system, f"{prompt}\n\n{retry}")
        usage = Usage(
            input_tokens=usage.input_tokens + result.input_tokens,
            output_tokens=usage.output_tokens + result.output_tokens,
            cost_usd=usage.cost_usd + result.cost_usd,
        )
        warnings.append(RETRIED_WARNING)
    if result.truncated:
        warnings.append(TRUNCATED_WARNING)
    if _abstains(result.text):
        return GeneratedAnswer(LLM_ABSTENTION, True, [], warnings, usage, result.finish_reason)
    answer, cited, citation_warnings = check_citations(result.text, set(sources))
    warnings.extend(citation_warnings)
    warnings.extend(
        f'Sentence without a citation: "{_quote(sentence)}"'
        for sentence in uncited_sentences(answer)
    )
    citations = [sources[pmid] for pmid in cited]
    return GeneratedAnswer(answer, False, citations, warnings, usage, result.finish_reason)


class VectorRAGPipeline:
    """Answers a question from re-ranked vector search results, with checked citations."""

    def __init__(
        self,
        *,
        retriever: Retrieval,
        llm: Generator,
        prompt: Prompt,
        abstention_retry: Prompt | None = None,
        citation_verifier: bool = False,
        model_lock: AbstractContextManager[object] | None = None,
        clock: Callable[[], float] = time.perf_counter,
    ) -> None:
        self.retriever = retriever
        self.llm = llm
        self.prompt = prompt
        # With the abstention guard: the note for one more call after an unexpected abstention.
        self.abstention_retry = abstention_retry
        self.citation_verifier = citation_verifier
        # The models are not safe to run from several threads at once; the LLM call is.
        self.model_lock = model_lock if model_lock is not None else threading.Lock()
        self._clock = clock

    @property
    def models(self) -> ModelNames:
        return ModelNames(
            query_encoder=self.retriever.models.query_encoder,
            reranker=self.retriever.models.reranker,
            llm=self.llm.model,
        )

    def warm_up(self) -> None:
        with self.model_lock:
            self.retriever.warm_up()

    def close(self) -> None:
        self.retriever.close()

    def health(self, condition: str) -> list[HealthCheck]:
        checks = []
        try:
            papers = self.retriever.check_store(condition)
            checks.append(HealthCheck(name="store", ok=True, detail=f"{papers:,} papers"))
        except (RetrieverError, sqlite3.Error, OSError) as error:
            checks.append(HealthCheck(name="store", ok=False, detail=str(error)))
        try:
            vectors = self.retriever.check_index(condition)
            checks.append(HealthCheck(name="pinecone", ok=True, detail=f"{vectors:,} vectors"))
        except VectorIndexError as error:
            checks.append(HealthCheck(name="pinecone", ok=False, detail=str(error)))
        models = self.models
        loaded = self.retriever.models_loaded
        names = ", ".join(name for name in (models.query_encoder, models.reranker) if name)
        detail = f"loaded: {names}" if loaded else "not loaded yet"
        checks.append(HealthCheck(name="models", ok=loaded, detail=detail))
        return checks

    def run(
        self,
        question: str,
        condition: str,
        top_n: int = DEFAULT_TOP_N,
        filters: RetrievalFilters | None = None,
        *,
        trace_id: str | None = None,
    ) -> QueryResponse:
        started = self._clock()
        with self.model_lock:
            retrieval = self.retriever.retrieve(question, condition, top_n=top_n, filters=filters)
        retrieved = self._clock()

        passing = [chunk for chunk in retrieval.chunks if not chunk.low_relevance]
        if retrieval.insufficient_evidence:
            generated = abstained()
        else:
            generated = generate_answer(
                self.llm,
                self.prompt.text,
                build_prompt(retrieval.question, passing),
                {chunk.pmid: citation_for(chunk) for chunk in passing},
                retry=retry_note(
                    self.abstention_retry, lambda: strong_sources(passing, retrieval.min_score)
                ),
            )
        finished = self._clock()

        response = QueryResponse(
            trace_id=trace_id or uuid.uuid4().hex,
            pipeline="vector",
            question=retrieval.question,
            condition=condition,
            answer=generated.answer,
            citations=generated.citations,
            sources=retrieval.chunks,
            insufficient_evidence=generated.insufficient,
            warnings=generated.warnings,
            timings=PipelineTimings(
                retrieval_ms=(retrieved - started) * 1000,
                generation_ms=(finished - retrieved) * 1000,
                total_ms=(finished - started) * 1000,
                retrieval=retrieval.timings,
            ),
            usage=generated.usage,
            finish_reason=generated.finish_reason,
            prompt_version=self.prompt.id,
            models=self.models,
        )
        if self.citation_verifier:
            response.warnings.extend(verify_citations(response))
        return response


def build_vector_pipeline(settings: Settings) -> VectorRAGPipeline:
    """The pipeline with the real retriever, LLM client and the configured answer prompt."""
    prompt = load_prompt("answer", settings.answer_prompt_version)
    llm = LLMClient(settings)
    return VectorRAGPipeline(
        retriever=build_retriever(settings),
        llm=llm,
        prompt=prompt,
        abstention_retry=abstention_retry_prompt(settings),
        citation_verifier=settings.citation_verifier == "warn",
    )
