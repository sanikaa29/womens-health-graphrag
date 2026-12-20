import json
from collections.abc import Callable
from pathlib import Path

import numpy as np
from pydantic import BaseModel, ValidationError

EMBEDDINGS_FILENAME = "embeddings.npy"
IDS_FILENAME = "embedding_ids.json"
MANIFEST_FILENAME = "embedding_manifest.json"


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


def load_manifest(directory: Path) -> EmbeddingManifest | None:
    """Reads only the manifest, without loading the embeddings themselves."""
    path = directory / MANIFEST_FILENAME
    try:
        return EmbeddingManifest.model_validate_json(path.read_text(encoding="utf-8"))
    except (ValidationError, ValueError, OSError):
        return None
