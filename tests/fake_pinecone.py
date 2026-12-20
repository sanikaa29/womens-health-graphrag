from collections.abc import Sequence
from types import SimpleNamespace
from typing import Any


class FakeIndex:
    """Keeps vectors in memory per namespace and answers like the Pinecone data plane."""

    def __init__(self, page_size: int = 2) -> None:
        self.namespaces: dict[str, dict[str, dict[str, Any]]] = {}
        self.page_size = page_size
        self.upserts: list[int] = []
        self.deletes: list[list[str]] = []
        self.failures: dict[str, list[Exception]] = {}
        self.stale_counts: list[int] = []

    def _fail(self, operation: str) -> None:
        pending = self.failures.get(operation)
        if pending:
            raise pending.pop(0)

    def upsert(self, *, vectors: Sequence[dict[str, Any]], namespace: str, **_: Any) -> None:
        self._fail("upsert")
        self.upserts.append(len(vectors))
        stored = self.namespaces.setdefault(namespace, {})
        for vector in vectors:
            stored[vector["id"]] = vector

    def delete(self, *, ids: Sequence[str], namespace: str) -> None:
        self._fail("delete")
        self.deletes.append(list(ids))
        for vector_id in ids:
            self.namespaces.get(namespace, {}).pop(vector_id, None)

    def list_paginated(
        self, *, namespace: str, pagination_token: str | None = None
    ) -> SimpleNamespace:
        self._fail("list")
        ids = sorted(self.namespaces.get(namespace, {}))
        start = int(pagination_token or 0)
        end = start + self.page_size
        return SimpleNamespace(
            vectors=[SimpleNamespace(id=vector_id) for vector_id in ids[start:end]],
            pagination=SimpleNamespace(next=str(end)) if end < len(ids) else None,
        )

    def describe_index_stats(self) -> SimpleNamespace:
        self._fail("stats")
        counts = {name: len(vectors) for name, vectors in self.namespaces.items()}
        if self.stale_counts:
            counts = {name: self.stale_counts.pop(0) for name in counts}
        return SimpleNamespace(
            namespaces={name: SimpleNamespace(vector_count=count) for name, count in counts.items()}
        )

    def query(
        self,
        *,
        vector: Sequence[float],
        top_k: int,
        namespace: str,
        filter: dict[str, Any] | None = None,
        include_metadata: bool = False,
    ) -> SimpleNamespace:
        self._fail("query")
        scored = [
            SimpleNamespace(
                id=stored["id"],
                score=float(sum(a * b for a, b in zip(vector, stored["values"], strict=True))),
                metadata=stored["metadata"] if include_metadata else None,
            )
            for stored in self.namespaces.get(namespace, {}).values()
            if not filter
            or all(stored["metadata"].get(key) == value for key, value in filter.items())
        ]
        scored.sort(key=lambda match: match.score, reverse=True)
        return SimpleNamespace(matches=scored[:top_k])


class FakePinecone:
    def __init__(
        self,
        *,
        existing: dict[str, tuple[int, str]] | None = None,
        index: FakeIndex | None = None,
    ) -> None:
        self.indexes = dict(existing or {})
        self.created: list[dict[str, Any]] = []
        self.data = index or FakeIndex()
        self.failures: list[Exception] = []

    def has_index(self, *, name: str) -> bool:
        if self.failures:
            raise self.failures.pop(0)
        return name in self.indexes

    def create_index(self, *, name: str, dimension: int, metric: str, spec: Any) -> None:
        self.created.append({"name": name, "dimension": dimension, "metric": metric, "spec": spec})
        self.indexes[name] = (dimension, metric)

    def describe_index(self, *, name: str) -> SimpleNamespace:
        dimension, metric = self.indexes[name]
        return SimpleNamespace(dimension=dimension, metric=metric)

    def Index(self, *, name: str) -> FakeIndex:  # noqa: N802 - mirrors the Pinecone client
        assert name in self.indexes
        return self.data
