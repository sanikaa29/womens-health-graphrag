import logging
import os
from collections.abc import Callable, Sequence
from typing import Any, Literal

import numpy as np
import torch
from tqdm import tqdm

from backend.config import Settings

logger = logging.getLogger(__name__)

EMBEDDING_DIMENSION = 768
ARTICLE_MAX_LENGTH = 512
QUERY_MAX_LENGTH = 64

type DeviceSetting = Literal["auto", "mps", "cpu"]
type ModelLoader = Callable[[str, str | None], tuple[Any, Any]]


def resolve_device(setting: DeviceSetting) -> str:
    mps_available = torch.backends.mps.is_available()
    if setting == "auto":
        return "mps" if mps_available else "cpu"
    if setting == "mps" and not mps_available:
        raise ValueError("EMBEDDING_DEVICE is mps, but MPS is not available on this machine")
    return setting


class ModelNotCachedError(Exception):
    pass


def _not_cached(model_name: str, revision: str | None) -> ModelNotCachedError:
    option = f" --revision {revision}" if revision else ""
    return ModelNotCachedError(
        f"{model_name}{f' at revision {revision}' if revision else ''} is not in the local "
        f"Hugging Face cache: download it with hf download {model_name}{option}"
    )


def load_pretrained(
    model_name: str, revision: str | None, *, local_files_only: bool = False
) -> tuple[Any, Any]:
    from transformers import AutoModel, AutoTokenizer

    options = {"revision": revision, "local_files_only": local_files_only}
    tokenizer = AutoTokenizer.from_pretrained(model_name, **options)
    model = AutoModel.from_pretrained(model_name, **options)
    return tokenizer, model


def cached_loader(loader: Callable[..., tuple[Any, Any]]) -> ModelLoader:
    """Wraps a loader so that it reads only the local cache and never contacts the Hub."""

    def load(model_name: str, revision: str | None) -> tuple[Any, Any]:
        # Loading .bin weights starts a background thread that asks the Hub for a safetensors
        # conversion, even with local_files_only; transformers skips it when this is set.
        os.environ["DISABLE_SAFETENSORS_CONVERSION"] = "true"
        try:
            return loader(model_name, revision, local_files_only=True)
        except OSError as error:
            raise _not_cached(model_name, revision) from error

    return load


def model_revision(model_name: str) -> str:
    """Returns the commit hash that the Hugging Face Hub currently serves for model_name."""
    from huggingface_hub import HfApi

    sha = HfApi().model_info(model_name).sha
    if not sha:
        raise ValueError(f"the Hugging Face Hub returned no revision for {model_name}")
    return sha


def cached_revision(model_name: str) -> str:
    """Returns the commit hash of the cached copy of model_name without contacting the Hub: the
    revision main points to or, for a model downloaded by commit hash, the only cached revision
    that holds a full model. Conversion branches such as refs/pr/N hold weights only."""
    from huggingface_hub import CacheNotFound, scan_cache_dir

    try:
        repos = scan_cache_dir().repos
    except CacheNotFound:
        raise _not_cached(model_name, None) from None
    revisions = [
        revision
        for repo in repos
        if repo.repo_id == model_name and repo.repo_type == "model"
        for revision in repo.revisions
    ]
    for revision in revisions:
        if "main" in revision.refs:
            return revision.commit_hash
    complete = sorted(
        revision.commit_hash
        for revision in revisions
        if any(file.file_name == "config.json" for file in revision.files)
    )
    if not complete:
        raise _not_cached(model_name, None)
    if len(complete) > 1:
        raise ModelNotCachedError(
            f"{model_name} has {len(complete)} cached revisions and none is marked main: "
            f"download the one to use with hf download {model_name} --revision <commit hash>"
        )
    return complete[0]


def require_cached(model_name: str, revision: str) -> None:
    """Raises ModelNotCachedError unless revision of model_name is in the local cache."""
    from huggingface_hub import try_to_load_from_cache

    if not isinstance(try_to_load_from_cache(model_name, "config.json", revision=revision), str):
        raise _not_cached(model_name, revision)


def _is_out_of_memory(error: Exception) -> bool:
    return isinstance(error, torch.OutOfMemoryError) or "out of memory" in str(error).lower()


class LazyModel:
    """A tokenizer and model pair, loaded on first use and kept in eval mode on one device."""

    def __init__(self, model_name: str, revision: str | None, loader: ModelLoader) -> None:
        self.model_name = model_name
        self.revision = revision
        self._loader = loader
        self._loaded: tuple[Any, Any] | None = None

    def load(self, device: str) -> tuple[Any, Any]:
        if self._loaded is None:
            tokenizer, model = self._loader(self.model_name, self.revision)
            model.to(device)
            model.eval()
            self._loaded = (tokenizer, model)
        return self._loaded


class BatchRunner:
    """Runs a model over inputs in batches. After an out-of-memory error the batch is retried
    at half the size, which is then kept for later calls."""

    def __init__(self, device: DeviceSetting, batch_size: int) -> None:
        if batch_size < 1:
            raise ValueError("batch_size must be at least 1")
        self.device = resolve_device(device)
        self.batch_size = batch_size

    def _release_memory(self) -> None:
        if self.device == "mps":
            torch.mps.empty_cache()

    def run[T](
        self,
        inputs: Sequence[T],
        forward: Callable[[Sequence[T]], np.ndarray],
        *,
        progress: bool = False,
        desc: str = "embedding",
        unit: str = "chunk",
    ) -> list[np.ndarray]:
        parts: list[np.ndarray] = []
        start = 0
        with tqdm(total=len(inputs), desc=desc, unit=unit, disable=not progress) as bar:
            while start < len(inputs):
                batch = inputs[start : start + self.batch_size]
                try:
                    parts.append(forward(batch))
                except (torch.OutOfMemoryError, RuntimeError) as error:
                    if not _is_out_of_memory(error) or self.batch_size == 1:
                        raise
                    self._release_memory()
                    self.batch_size = max(self.batch_size // 2, 1)
                    logger.warning("out of memory: retrying with batch size %d", self.batch_size)
                    continue
                start += len(batch)
                bar.update(len(batch))
        return parts


class MedCPTEncoder:
    """MedCPT article and query encoders. Embeddings are the raw [CLS] vectors, which MedCPT
    is trained to compare by inner product, so they are not normalized."""

    def __init__(
        self,
        *,
        article_model: str,
        query_model: str,
        article_revision: str | None = None,
        query_revision: str | None = None,
        device: DeviceSetting = "auto",
        batch_size: int = 32,
        loader: ModelLoader = load_pretrained,
    ) -> None:
        self._runner = BatchRunner(device, batch_size)
        self._article = LazyModel(article_model, article_revision, loader)
        self._query = LazyModel(query_model, query_revision, loader)

    @property
    def device(self) -> str:
        return self._runner.device

    @property
    def batch_size(self) -> int:
        return self._runner.batch_size

    @classmethod
    def from_settings(
        cls,
        settings: Settings,
        *,
        article_revision: str | None = None,
        query_revision: str | None = None,
        device: DeviceSetting | None = None,
        loader: ModelLoader = load_pretrained,
    ) -> "MedCPTEncoder":
        return cls(
            article_model=settings.article_encoder_model,
            query_model=settings.query_encoder_model,
            article_revision=article_revision,
            query_revision=query_revision,
            device=device or settings.embedding_device,
            batch_size=settings.embedding_batch_size,
            loader=loader,
        )

    def encode_articles(
        self, pairs: Sequence[tuple[str, str]], *, progress: bool = False
    ) -> np.ndarray:
        """Encodes (title, text) pairs, the way MedCPT's article encoder was trained."""

        def forward(batch: Sequence[tuple[str, str]]) -> np.ndarray:
            titles = [title for title, _ in batch]
            texts = [text for _, text in batch]
            return self._forward(self._article, ARTICLE_MAX_LENGTH, titles, texts)

        return self._encode(self._article, pairs, forward, progress)

    def encode_queries(self, queries: Sequence[str]) -> np.ndarray:
        def forward(batch: Sequence[str]) -> np.ndarray:
            return self._forward(self._query, QUERY_MAX_LENGTH, list(batch))

        return self._encode(self._query, queries, forward, progress=False)

    def _forward(self, side: LazyModel, max_length: int, *texts: list[str]) -> np.ndarray:
        tokenizer, model = side.load(self.device)
        encoded = tokenizer(
            *texts, truncation=True, padding=True, max_length=max_length, return_tensors="pt"
        )
        encoded = {key: value.to(self.device) for key, value in encoded.items()}
        with torch.inference_mode():
            output = model(**encoded).last_hidden_state[:, 0, :]
        return output.float().cpu().numpy()

    def _encode[T](
        self,
        side: LazyModel,
        inputs: Sequence[T],
        forward: Callable[[Sequence[T]], np.ndarray],
        progress: bool,
    ) -> np.ndarray:
        parts = self._runner.run(inputs, forward, progress=progress)
        if not parts:
            return np.empty((0, EMBEDDING_DIMENSION), dtype=np.float32)
        embeddings = np.concatenate(parts).astype(np.float32, copy=False)
        if embeddings.shape[1] != EMBEDDING_DIMENSION:
            raise ValueError(
                f"{side.model_name} produced {embeddings.shape[1]}-dimensional embeddings, "
                f"expected {EMBEDDING_DIMENSION}"
            )
        return embeddings
