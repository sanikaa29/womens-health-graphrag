import re
import sqlite3
import threading
import time
import uuid
from collections.abc import Callable, Sequence
from contextlib import AbstractContextManager
from typing import Protocol

from backend.config import Settings
from backend.llm import LLMClient, LLMResult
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


class VectorRAGPipeline:
    """Answers a question from re-ranked vector search results, with checked citations."""

    def __init__(
        self,
        *,
        retriever: Retrieval,
        llm: Generator,
        prompt: Prompt,
        model_lock: AbstractContextManager[object] | None = None,
        clock: Callable[[], float] = time.perf_counter,
    ) -> None:
        self._retriever = retriever
        self._llm = llm
        self._prompt = prompt
        # The models are not safe to run from several threads at once; the LLM call is.
        self._model_lock = model_lock if model_lock is not None else threading.Lock()
        self._clock = clock

    @property
    def models(self) -> ModelNames:
        return ModelNames(
            query_encoder=self._retriever.models.query_encoder,
            reranker=self._retriever.models.reranker,
            llm=self._llm.model,
        )

    def warm_up(self) -> None:
        with self._model_lock:
            self._retriever.warm_up()

    def close(self) -> None:
        self._retriever.close()

    def health(self, condition: str) -> list[HealthCheck]:
        checks = []
        try:
            papers = self._retriever.check_store(condition)
            checks.append(HealthCheck(name="store", ok=True, detail=f"{papers:,} papers"))
        except (RetrieverError, sqlite3.Error, OSError) as error:
            checks.append(HealthCheck(name="store", ok=False, detail=str(error)))
        try:
            vectors = self._retriever.check_index(condition)
            checks.append(HealthCheck(name="pinecone", ok=True, detail=f"{vectors:,} vectors"))
        except VectorIndexError as error:
            checks.append(HealthCheck(name="pinecone", ok=False, detail=str(error)))
        models = self.models
        loaded = self._retriever.models_loaded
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
        with self._model_lock:
            retrieval = self._retriever.retrieve(question, condition, top_n=top_n, filters=filters)
        retrieved = self._clock()

        warnings: list[str] = []
        citations: list[Citation] = []
        usage = Usage()
        finish_reason = None
        passing = [chunk for chunk in retrieval.chunks if not chunk.low_relevance]
        insufficient = bool(retrieval.insufficient_evidence)
        if insufficient:
            answer = ABSTENTION_ANSWER
        else:
            result = self._llm.generate(
                self._prompt.text, build_prompt(retrieval.question, passing)
            )
            usage = Usage(
                input_tokens=result.input_tokens,
                output_tokens=result.output_tokens,
                cost_usd=result.cost_usd,
            )
            finish_reason = result.finish_reason
            if result.truncated:
                warnings.append(TRUNCATED_WARNING)
            if result.text.strip().strip('"') == LLM_ABSTENTION:
                answer, insufficient = LLM_ABSTENTION, True
            else:
                by_pmid = {chunk.pmid: chunk for chunk in passing}
                answer, cited, citation_warnings = check_citations(result.text, set(by_pmid))
                warnings.extend(citation_warnings)
                warnings.extend(
                    f'Sentence without a citation: "{_quote(sentence)}"'
                    for sentence in uncited_sentences(answer)
                )
                citations = [
                    Citation(
                        pmid=pmid,
                        title=by_pmid[pmid].title,
                        year=by_pmid[pmid].year,
                        study_type=by_pmid[pmid].study_type,
                        journal=by_pmid[pmid].journal,
                        url=PUBMED_URL.format(pmid=pmid),
                    )
                    for pmid in cited
                ]
        finished = self._clock()

        return QueryResponse(
            trace_id=trace_id or uuid.uuid4().hex,
            pipeline="vector",
            question=retrieval.question,
            condition=condition,
            answer=answer,
            citations=citations,
            sources=retrieval.chunks,
            insufficient_evidence=insufficient,
            warnings=warnings,
            timings=PipelineTimings(
                retrieval_ms=(retrieved - started) * 1000,
                generation_ms=(finished - retrieved) * 1000,
                total_ms=(finished - started) * 1000,
                retrieval=retrieval.timings,
            ),
            usage=usage,
            finish_reason=finish_reason,
            prompt_version=self._prompt.id,
            models=self.models,
        )


def build_vector_pipeline(settings: Settings) -> VectorRAGPipeline:
    """The pipeline with the real retriever, LLM client and the configured answer prompt."""
    prompt = load_prompt("answer", settings.answer_prompt_version)
    llm = LLMClient(settings)
    return VectorRAGPipeline(retriever=build_retriever(settings), llm=llm, prompt=prompt)
