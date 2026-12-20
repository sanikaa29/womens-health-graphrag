import argparse
import json
import logging
import sys
import time
from collections.abc import Callable, Sequence
from pathlib import Path

import numpy as np
from pydantic import BaseModel, ValidationError

from backend.config import PROJECT_ROOT, Settings, get_settings
from backend.retrieval.chunk_store import ChunkStore
from backend.retrieval.encoders import EMBEDDING_DIMENSION, MedCPTEncoder, model_revision
from backend.retrieval.records import Chunk, StoredPaper
from backend.retrieval.vector_index import Vector, VectorIndex, clean_metadata
from ingestion.s01_search_pubmed import display_path
from ingestion.s04_build_store import BUILT_AT_KEY, STORE_FILENAME

logger = logging.getLogger(__name__)

PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
EMBEDDINGS_FILENAME = "embeddings.npy"
IDS_FILENAME = "embedding_ids.json"
MANIFEST_FILENAME = "embedding_manifest.json"
CONSISTENCY_SAMPLE = 8
MIN_COSINE = 0.999
SMOKE_QUESTIONS = (
    "Does metformin improve insulin resistance in PCOS?",
    "Letrozole versus clomiphene for ovulation induction",
    "Is PCOS associated with depression?",
)
SMOKE_TOP_K = 5
COUNT_TIMEOUT_S = 180.0
COUNT_POLL_S = 3.0
PROJECT_LOGGERS = ("ingestion", "backend")


class Revisions(BaseModel):
    article: str
    query: str


class EmbeddingManifest(BaseModel):
    article_model: str
    article_revision: str
    query_model: str
    query_revision: str
    dimension: int
    chunk_count: int
    store_built_at: str
    device: str
    batch_size: int
    seconds: float


class SavedEmbeddings(BaseModel, arbitrary_types_allowed=True):
    embeddings: np.ndarray
    ids: list[str]
    manifest: EmbeddingManifest


class ConsistencyResult(BaseModel):
    chunk_ids: list[str]
    cosines: list[float]

    @property
    def passed(self) -> bool:
        return min(self.cosines, default=1.0) >= MIN_COSINE


def _write_atomic(path: Path, write: Callable[[Path], None]) -> None:
    tmp_path = path.with_name(f"{path.name}.tmp")
    write(tmp_path)
    tmp_path.replace(path)


def save_embeddings(directory: Path, saved: SavedEmbeddings) -> None:
    directory.mkdir(parents=True, exist_ok=True)

    def write_array(path: Path) -> None:
        with path.open("wb") as f:
            np.save(f, saved.embeddings)

    _write_atomic(directory / EMBEDDINGS_FILENAME, write_array)
    _write_atomic(
        directory / IDS_FILENAME,
        lambda path: path.write_text(json.dumps(saved.ids), encoding="utf-8"),
    )
    # The manifest is written last: its presence marks the embeddings as complete.
    _write_atomic(
        directory / MANIFEST_FILENAME,
        lambda path: path.write_text(saved.manifest.model_dump_json(indent=2), encoding="utf-8"),
    )


def load_embeddings(directory: Path) -> SavedEmbeddings | None:
    paths = [directory / name for name in (EMBEDDINGS_FILENAME, IDS_FILENAME, MANIFEST_FILENAME)]
    if not all(path.exists() for path in paths):
        return None
    try:
        manifest = EmbeddingManifest.model_validate_json(paths[2].read_text(encoding="utf-8"))
        ids = json.loads(paths[1].read_text(encoding="utf-8"))
        embeddings = np.load(paths[0])
    except (ValidationError, ValueError, OSError):
        return None
    if embeddings.shape != (len(ids), manifest.dimension) or len(ids) != manifest.chunk_count:
        return None
    return SavedEmbeddings(embeddings=embeddings, ids=ids, manifest=manifest)


def is_current(
    saved: SavedEmbeddings | None,
    *,
    settings: Settings,
    revisions: Revisions,
    store_built_at: str,
    chunk_ids: Sequence[str],
) -> bool:
    if saved is None:
        return False
    manifest = saved.manifest
    return (
        manifest.article_model == settings.article_encoder_model
        and manifest.query_model == settings.query_encoder_model
        and manifest.article_revision == revisions.article
        and manifest.query_revision == revisions.query
        and manifest.store_built_at == store_built_at
        and saved.ids == list(chunk_ids)
    )


def chunk_metadata(chunk: Chunk, paper: StoredPaper) -> dict[str, str | int | float]:
    return clean_metadata(
        {
            "pmid": chunk.pmid,
            "condition": paper.condition,
            "year": paper.year,
            "study_type": paper.study_type,
            "evidence_weight": paper.evidence_weight,
            "tier": paper.tier,
            "section": chunk.section,
        }
    )


def build_vectors(
    chunks: Sequence[Chunk], embeddings: np.ndarray, papers: dict[str, StoredPaper]
) -> list[Vector]:
    return [
        Vector(
            id=chunk.chunk_id,
            values=embedding.tolist(),
            metadata=chunk_metadata(chunk, papers[chunk.pmid]),
        )
        for chunk, embedding in zip(chunks, embeddings, strict=True)
    ]


def embed_chunks(
    encoder: MedCPTEncoder,
    chunks: Sequence[Chunk],
    *,
    settings: Settings,
    revisions: Revisions,
    store_built_at: str,
    progress: bool = True,
    clock: Callable[[], float] = time.perf_counter,
) -> SavedEmbeddings:
    start = clock()
    embeddings = encoder.encode_articles(
        [(chunk.title, chunk.text) for chunk in chunks], progress=progress
    )
    manifest = EmbeddingManifest(
        article_model=settings.article_encoder_model,
        article_revision=revisions.article,
        query_model=settings.query_encoder_model,
        query_revision=revisions.query,
        dimension=EMBEDDING_DIMENSION,
        chunk_count=len(chunks),
        store_built_at=store_built_at,
        device=encoder.device,
        batch_size=encoder.batch_size,
        seconds=round(clock() - start, 1),
    )
    return SavedEmbeddings(
        embeddings=embeddings, ids=[chunk.chunk_id for chunk in chunks], manifest=manifest
    )


def wait_for_count(
    index: VectorIndex,
    expected: int,
    *,
    timeout: float = COUNT_TIMEOUT_S,
    poll: float = COUNT_POLL_S,
    clock: Callable[[], float] = time.monotonic,
    sleep: Callable[[float], None] = time.sleep,
) -> int:
    """Pinecone serverless counts lag behind writes; polls until the namespace settles."""
    deadline = clock() + timeout
    while True:
        count = index.count()
        if count == expected or clock() >= deadline:
            return count
        sleep(poll)


def sync_index(
    index: VectorIndex,
    vectors: Callable[[], list[Vector]],
    chunk_ids: Sequence[str],
    *,
    changed: bool,
) -> tuple[int, int]:
    """Upserts all vectors unless the namespace already holds exactly these chunk IDs and
    nothing was re-embedded. Returns (upserted, deleted)."""
    existing = index.ids()
    wanted = set(chunk_ids)
    if not changed and existing == wanted:
        return 0, 0
    deleted = index.delete(sorted(existing - wanted))
    upserted = index.upsert(vectors())
    return upserted, deleted


def consistency_check(
    cpu_encoder: MedCPTEncoder,
    chunks: Sequence[Chunk],
    embeddings: np.ndarray,
    sample: int = CONSISTENCY_SAMPLE,
) -> ConsistencyResult:
    positions = sorted({int(i) for i in np.linspace(0, len(chunks) - 1, min(sample, len(chunks)))})
    picked = [chunks[i] for i in positions]
    fresh = cpu_encoder.encode_articles([(chunk.title, chunk.text) for chunk in picked])
    stored = embeddings[positions]
    cosines = (fresh * stored).sum(axis=1) / (
        np.linalg.norm(fresh, axis=1) * np.linalg.norm(stored, axis=1)
    )
    return ConsistencyResult(
        chunk_ids=[chunk.chunk_id for chunk in picked], cosines=[float(c) for c in cosines]
    )


def smoke_search(
    encoder: MedCPTEncoder,
    index: VectorIndex,
    store: ChunkStore,
    questions: Sequence[str] = SMOKE_QUESTIONS,
    top_k: int = SMOKE_TOP_K,
) -> str:
    lines = []
    for question, vector in zip(questions, encoder.encode_queries(questions), strict=True):
        lines.append(f"Q: {question}")
        for match in index.query(vector.tolist(), top_k):
            paper = store.get_paper(str(match.metadata.get("pmid", "")))
            title = paper.title if paper else "(paper not in the chunk store)"
            year = match.metadata.get("year", "-")
            study_type = match.metadata.get("study_type", "-")
            lines.append(
                f"  {match.score:7.2f}  {match.metadata.get('pmid', '-'):>8}  {year}  "
                f"{study_type:<24}  {title}"
            )
    return "\n".join(lines)


def format_summary(manifest: EmbeddingManifest, embedded: int, vectors: int, upserted: int) -> str:
    source = "embedded now" if embedded else "reused from the saved embeddings"
    return "\n".join(
        [
            f"Chunks embedded: {embedded:,} ({manifest.chunk_count:,} {source})",
            f"  device {manifest.device}, batch size {manifest.batch_size}, "
            f"{manifest.seconds:.1f} s",
            f"  {manifest.article_model}@{manifest.article_revision[:7]}",
            f"  {manifest.query_model}@{manifest.query_revision[:7]}",
            f"Vectors upserted: {upserted:,}",
            f"Vectors in the namespace: {vectors:,}",
        ]
    )


def resolve_revisions(settings: Settings) -> Revisions:
    return Revisions(
        article=model_revision(settings.article_encoder_model),
        query=model_revision(settings.query_encoder_model),
    )


def build_encoder(
    settings: Settings, revisions: Revisions, device: str | None = None
) -> MedCPTEncoder:
    return MedCPTEncoder.from_settings(
        settings,
        article_revision=revisions.article,
        query_revision=revisions.query,
        device=device,
    )


def build_index(settings: Settings, namespace: str) -> VectorIndex:
    from pinecone import Pinecone

    if settings.pinecone_api_key is None:
        raise SystemExit("PINECONE_API_KEY is not set in .env")
    client = Pinecone(api_key=settings.pinecone_api_key.get_secret_value())
    return VectorIndex(client, settings.pinecone_index, namespace)


def parse_args(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Embed chunks with MedCPT and index them.")
    parser.add_argument("--condition", required=True, help="key in config/conditions.yaml")
    parser.add_argument(
        "--force", action="store_true", help="embed and upsert again even if up to date"
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="run the consistency check and smoke search even when nothing changed",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    # Client libraries log every HTTP request at INFO; only this project's messages are shown.
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(message)s")
    for name in PROJECT_LOGGERS:
        logging.getLogger(name).setLevel(logging.INFO)
    settings = get_settings()

    directory = PROCESSED_DIR / args.condition
    store_path = directory / STORE_FILENAME
    if not store_path.exists():
        raise SystemExit(
            f"{display_path(store_path)} not found: run "
            f"python -m ingestion.s04_build_store --condition {args.condition} first"
        )

    with ChunkStore(store_path) as store:
        store_built_at = store.build_info().get(BUILT_AT_KEY)
        if store_built_at is None:
            raise SystemExit(
                f"{display_path(store_path)} has no build time: rebuild it with "
                f"python -m ingestion.s04_build_store --condition {args.condition} --force"
            )
        chunks = [chunk for batch in store.iter_chunks() for chunk in batch]
        chunk_ids = [chunk.chunk_id for chunk in chunks]
        revisions = resolve_revisions(settings)
        encoder = build_encoder(settings, revisions)

        saved = load_embeddings(directory)
        current = is_current(
            saved,
            settings=settings,
            revisions=revisions,
            store_built_at=store_built_at,
            chunk_ids=chunk_ids,
        )
        if saved is not None and current and not args.force:
            embedded = 0
        else:
            if saved is not None and not args.force:
                print("Chunks, models or their revisions have changed: embedding again")
            saved = embed_chunks(
                encoder,
                chunks,
                settings=settings,
                revisions=revisions,
                store_built_at=store_built_at,
            )
            save_embeddings(directory, saved)
            embedded = len(chunks)

        index = build_index(settings, args.condition)
        if index.ensure_index():
            print(f"Created Pinecone index {index.index_name}")

        def vectors() -> list[Vector]:
            papers = {pmid: store.get_paper(pmid) for pmid in {c.pmid for c in chunks}}
            return build_vectors(chunks, saved.embeddings, papers)

        upserted, deleted = sync_index(
            index, vectors, chunk_ids, changed=bool(embedded) or args.force
        )
        if deleted:
            print(f"Deleted {deleted:,} vectors of chunks that are no longer in the store")
        count = wait_for_count(index, len(chunk_ids)) if upserted or deleted else index.count()

        print(format_summary(saved.manifest, embedded, count, upserted))
        if count != len(chunk_ids):
            logger.warning(
                "the namespace holds %d vectors, expected %d; Pinecone may still be catching up",
                count,
                len(chunk_ids),
            )

        if embedded or upserted or args.check:
            result = consistency_check(
                build_encoder(settings, revisions, device="cpu"), chunks, saved.embeddings
            )
            print(
                f"Consistency ({len(result.cosines)} chunks re-embedded on cpu): "
                f"min cosine {min(result.cosines):.6f} (need {MIN_COSINE})"
            )
            if not result.passed:
                raise SystemExit(
                    "stored embeddings differ from cpu embeddings: re-run with --force"
                )
            print(smoke_search(encoder, index, store))
    return 0


if __name__ == "__main__":
    sys.exit(main())
