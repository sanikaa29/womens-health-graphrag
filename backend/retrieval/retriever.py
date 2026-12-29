import logging
import time
from collections.abc import Callable, Sequence
from pathlib import Path
from types import TracebackType
from typing import Any, Protocol, Self

import numpy as np
from pydantic import BaseModel, Field, model_validator

from backend.config import PROCESSED_DIR, Settings, load_conditions
from backend.retrieval.chunk_store import STORE_FILENAME, ChunkStore
from backend.retrieval.embedding_manifest import load_manifest
from backend.retrieval.encoders import (
    MedCPTEncoder,
    cached_loader,
    cached_revision,
    load_pretrained,
    require_cached,
)
from backend.retrieval.records import Chunk, StoredPaper
from backend.retrieval.reranker import MedCPTReranker, load_cross_encoder
from backend.retrieval.vector_index import Match, VectorIndex, VectorIndexError, pinecone_client

logger = logging.getLogger(__name__)

DEFAULT_TOP_K = 50
DEFAULT_TOP_N = 8
# With fewer passing chunks than this, the answer step should abstain.
MIN_PASSING_CHUNKS = 2


class RetrieverError(Exception):
    pass


class QueryEncoder(Protocol):
    def encode_queries(self, queries: Sequence[str]) -> np.ndarray: ...


class Reranker(Protocol):
    @property
    def revision(self) -> str | None: ...

    def score(self, question: str, documents: Sequence[tuple[str, str]]) -> np.ndarray: ...


class VectorSearch(Protocol):
    retries: int

    def query(
        self, vector: Sequence[float], top_k: int, filter: dict[str, Any] | None = None
    ) -> list[Match]: ...

    def ping(self) -> int: ...


class RetrieverModels(BaseModel):
    query_encoder: str
    reranker: str | None


class RetrievalFilters(BaseModel):
    year_from: int | None = None
    year_to: int | None = None
    study_types: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def _check_years(self) -> Self:
        if (
            self.year_from is not None
            and self.year_to is not None
            and self.year_from > self.year_to
        ):
            raise ValueError("year_from must not be later than year_to")
        return self

    def to_pinecone(self) -> dict[str, Any] | None:
        conditions: dict[str, Any] = {}
        years: dict[str, int] = {}
        if self.year_from is not None:
            years["$gte"] = self.year_from
        if self.year_to is not None:
            years["$lte"] = self.year_to
        if years:
            conditions["year"] = years
        if self.study_types:
            conditions["study_type"] = {"$in": list(self.study_types)}
        return conditions or None


class RetrievedChunk(BaseModel):
    chunk_id: str
    pmid: str
    title: str
    year: int | None
    journal: str | None
    study_type: str
    evidence_weight: float
    section: str
    text: str
    vector_score: float
    rerank_score: float | None
    rank: int
    low_relevance: bool


class RetrievalTimings(BaseModel):
    encode_ms: float
    vector_search_ms: float
    chunk_lookup_ms: float
    rerank_ms: float
    total_ms: float


class RetrievalResult(BaseModel):
    question: str
    condition: str
    chunks: list[RetrievedChunk]
    candidates: int
    reranked: bool
    min_score: float
    # None without re-ranking: the threshold applies to re-rank scores only.
    insufficient_evidence: bool | None
    reranker_revision: str | None
    timings: RetrievalTimings
    pinecone_retries: int = 0


class _Candidate(BaseModel):
    chunk: Chunk
    paper: StoredPaper
    vector_score: float
    rerank_score: float | None = None


class Retriever:
    """Vector search followed by cross-encoder re-ranking, shared by the RAG pipelines."""

    def __init__(
        self,
        *,
        encoder: QueryEncoder,
        reranker: Reranker | None,
        index_for: Callable[[str], VectorSearch],
        store_for: Callable[[str], ChunkStore],
        min_score: float,
        models: RetrieverModels | None = None,
        clock: Callable[[], float] = time.perf_counter,
    ) -> None:
        self.models = models or RetrieverModels(query_encoder="unknown", reranker=None)
        self.models_loaded = False
        self._encoder = encoder
        self._reranker = reranker
        self._index_for = index_for
        self._store_for = store_for
        self.min_score = min_score
        self._clock = clock
        self._indexes: dict[str, VectorSearch] = {}
        self._stores: dict[str, ChunkStore] = {}

    @property
    def query_encoder(self) -> QueryEncoder:
        return self._encoder

    def chunk_store(self, condition: str) -> ChunkStore:
        return self._store(condition)

    def close(self) -> None:
        for store in self._stores.values():
            store.close()
        self._stores.clear()

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        self.close()

    def warm_up(self) -> None:
        """Loads the models now rather than on the first question."""
        self._encoder.encode_queries(["warm up"])
        if self._reranker is not None:
            self._reranker.score("warm up", [("warm up", "warm up")])
        self.models_loaded = True

    def check_store(self, condition: str) -> int:
        """Returns the number of papers in the condition's store; raises if it is unreadable."""
        return self._store(condition).paper_count()

    def check_index(self, condition: str) -> int:
        """Returns the number of vectors in the condition's namespace after one request."""
        return self._index(condition).ping()

    def _index(self, condition: str) -> VectorSearch:
        if condition not in self._indexes:
            self._indexes[condition] = self._index_for(condition)
        return self._indexes[condition]

    def _store(self, condition: str) -> ChunkStore:
        if condition not in self._stores:
            self._stores[condition] = self._store_for(condition)
        return self._stores[condition]

    def _lookup(self, store: ChunkStore, matches: list[Match]) -> list[_Candidate]:
        chunks = {
            chunk.chunk_id: chunk for chunk in store.get_chunks([m.chunk_id for m in matches])
        }
        papers: dict[str, StoredPaper | None] = {}
        candidates: list[_Candidate] = []
        for match in matches:
            chunk = chunks.get(match.chunk_id)
            if chunk is None:
                logger.warning("chunk %s is in the index but not in the store", match.chunk_id)
                continue
            if chunk.pmid not in papers:
                papers[chunk.pmid] = store.get_paper(chunk.pmid)
            paper = papers[chunk.pmid]
            if paper is None:
                logger.warning("paper %s is not in the store", chunk.pmid)
                continue
            candidates.append(_Candidate(chunk=chunk, paper=paper, vector_score=match.score))
        return candidates

    def retrieve(
        self,
        question: str,
        condition: str,
        top_k: int = DEFAULT_TOP_K,
        top_n: int = DEFAULT_TOP_N,
        filters: RetrievalFilters | None = None,
        *,
        rerank: bool = True,
    ) -> RetrievalResult:
        question = question.strip()
        if not question:
            raise ValueError("question must not be empty")
        if top_k < 1 or top_n < 1:
            raise ValueError("top_k and top_n must be at least 1")
        if rerank and self._reranker is None:
            raise ValueError("this retriever has no re-ranker")

        started = self._clock()
        vector = self._encoder.encode_queries([question])[0]
        encoded = self._clock()
        index = self._index(condition)
        retries_before = index.retries
        matches = index.query(
            vector.tolist(), top_k, filter=filters.to_pinecone() if filters else None
        )
        searched = self._clock()
        candidates = self._lookup(self._store(condition), matches)
        looked_up = self._clock()
        if rerank and candidates:
            scores = self._reranker.score(
                question, [(c.paper.title, c.chunk.text) for c in candidates]
            )
            for candidate, score in zip(candidates, scores, strict=True):
                candidate.rerank_score = float(score)
            candidates.sort(key=lambda c: c.rerank_score, reverse=True)
        else:
            candidates.sort(key=lambda c: c.vector_score, reverse=True)
        reranked_at = self._clock()

        best: dict[str, _Candidate] = {}
        for candidate in candidates:
            best.setdefault(candidate.chunk.pmid, candidate)
        chunks = [
            self._to_chunk(candidate, rank, rerank)
            for rank, candidate in enumerate(list(best.values())[:top_n], start=1)
        ]
        passing = sum(not chunk.low_relevance for chunk in chunks)
        finished = self._clock()

        return RetrievalResult(
            question=question,
            condition=condition,
            chunks=chunks,
            candidates=len(matches),
            reranked=rerank,
            min_score=self.min_score,
            insufficient_evidence=passing < MIN_PASSING_CHUNKS if rerank else None,
            reranker_revision=self._reranker.revision if rerank else None,
            pinecone_retries=index.retries - retries_before,
            timings=RetrievalTimings(
                encode_ms=(encoded - started) * 1000,
                vector_search_ms=(searched - encoded) * 1000,
                chunk_lookup_ms=(looked_up - searched) * 1000,
                rerank_ms=(reranked_at - looked_up) * 1000 if rerank else 0.0,
                total_ms=(finished - started) * 1000,
            ),
        )

    def _to_chunk(self, candidate: _Candidate, rank: int, reranked: bool) -> RetrievedChunk:
        chunk, paper = candidate.chunk, candidate.paper
        return RetrievedChunk(
            chunk_id=chunk.chunk_id,
            pmid=chunk.pmid,
            title=paper.title,
            year=paper.year,
            journal=paper.journal,
            study_type=paper.study_type,
            evidence_weight=paper.evidence_weight,
            section=chunk.section,
            text=chunk.text,
            vector_score=candidate.vector_score,
            rerank_score=candidate.rerank_score,
            rank=rank,
            low_relevance=reranked and candidate.rerank_score < self.min_score,
        )


def query_encoder_revision(settings: Settings, processed_dir: Path) -> str:
    """The query encoder must match the article encoder that built the index, so its revision
    comes from the embedding manifests rather than from the Hub."""
    manifests = [
        manifest
        for condition in load_conditions()
        if (manifest := load_manifest(processed_dir / condition)) is not None
    ]
    if not manifests:
        raise RetrieverError("no embedding manifest found: run make index first")
    revisions = {(m.query_model, m.query_revision) for m in manifests}
    if len(revisions) > 1:
        raise RetrieverError("conditions were indexed with different query encoders")
    model, revision = revisions.pop()
    if model != settings.query_encoder_model:
        raise RetrieverError(
            f"the index was built for {model}, but QUERY_ENCODER_MODEL is "
            f"{settings.query_encoder_model}: run make index again"
        )
    return revision


def build_query_encoder(
    settings: Settings, processed_dir: Path = PROCESSED_DIR
) -> tuple[MedCPTEncoder, str]:
    """The query encoder alone, named with its revision; the article encoder is never loaded."""
    query_revision = query_encoder_revision(settings, processed_dir)
    require_cached(settings.query_encoder_model, query_revision)
    encoder = MedCPTEncoder.from_settings(
        settings, query_revision=query_revision, loader=cached_loader(load_pretrained)
    )
    return encoder, query_encoder_name(settings, query_revision)


def query_encoder_name(settings: Settings, revision: str) -> str:
    return f"{settings.query_encoder_model}@{revision[:7]}"


def build_retriever(
    settings: Settings, *, rerank: bool = True, processed_dir: Path = PROCESSED_DIR
) -> Retriever:
    try:
        client = pinecone_client(settings)
    except VectorIndexError as error:
        raise RetrieverError(str(error)) from None

    def store_for(condition: str) -> ChunkStore:
        path = processed_dir / condition / STORE_FILENAME
        if not path.is_file():
            raise RetrieverError(f"no chunk store for {condition}: run make ingest first")
        return ChunkStore(path)

    # Serving never contacts the Hugging Face Hub: models and their revisions come from the
    # local cache, and a model that is not cached fails here rather than on the first question.
    encoder, query_encoder = build_query_encoder(settings, processed_dir)
    reranker = None
    if rerank:
        reranker = MedCPTReranker.from_settings(
            settings,
            revision=cached_revision(settings.reranker_model),
            loader=cached_loader(load_cross_encoder),
        )
    models = RetrieverModels(
        query_encoder=query_encoder,
        reranker=f"{reranker.model_name}@{(reranker.revision or '')[:7]}" if reranker else None,
    )
    return Retriever(
        encoder=encoder,
        reranker=reranker,
        index_for=lambda condition: VectorIndex(client, settings.pinecone_index, condition),
        store_for=store_for,
        min_score=settings.retrieval_min_score,
        models=models,
    )
