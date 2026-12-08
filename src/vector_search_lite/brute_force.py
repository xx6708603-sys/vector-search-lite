"""Exact brute-force k-nearest-neighbour index."""

from __future__ import annotations

from typing import Any, Hashable, Iterable, Sequence

from .distances import distance, validate_metric
from .types import SearchResult


class BruteForceIndex:
    """Exact kNN by scanning every stored vector.

    Parameters
    ----------
    dim:
        Vector dimensionality. Every added vector and every query
        must have exactly this length.
    metric:
        One of ``"cosine"``, ``"ip"``, ``"l2"``.
    """

    def __init__(self, dim: int, metric: str = "cosine") -> None:
        if dim <= 0:
            raise ValueError("dim must be positive")
        self.dim = dim
        self.metric = validate_metric(metric)
        self._vectors: dict[Hashable, tuple[float, ...]] = {}
        self._metadata: dict[Hashable, dict[str, Any]] = {}

    # -- mutation -----------------------------------------------------
    def add(
        self,
        id: Hashable,
        vector: Sequence[float],
        metadata: dict[str, Any] | None = None,
    ) -> None:
        """Add (or replace) one vector."""
        vec = self._validate(vector)
        self._vectors[id] = vec
        self._metadata[id] = dict(metadata) if metadata else {}

    def add_many(
        self,
        items: Iterable[tuple[Hashable, Sequence[float]]]
        | Iterable[tuple[Hashable, Sequence[float], dict[str, Any] | None]],
    ) -> None:
        for item in items:
            if len(item) == 2:  # type: ignore[arg-type]
                id_, vec = item  # type: ignore[misc]
                self.add(id_, vec)
            else:
                id_, vec, meta = item  # type: ignore[misc]
                self.add(id_, vec, meta)

    def remove(self, id: Hashable) -> bool:
        if id in self._vectors:
            del self._vectors[id]
            self._metadata.pop(id, None)
            return True
        return False

    # -- query --------------------------------------------------------
    def search(self, query: Sequence[float], k: int = 10) -> list[SearchResult]:
        """Return the ``k`` closest vectors, nearest first.

        If ``k`` exceeds the index size, all vectors are returned.
        An empty index returns an empty list.
        """
        if k <= 0:
            raise ValueError("k must be positive")
        q = self._validate(query)
        scored = [
            SearchResult(
                id=vid,
                distance=distance(q, vec, self.metric),
                metadata=dict(self._metadata.get(vid, {})),
            )
            for vid, vec in self._vectors.items()
        ]
        scored.sort(key=lambda r: (r.distance, str(r.id)))
        return scored[:k]

    # -- helpers ------------------------------------------------------
    def _validate(self, vector: Sequence[float]) -> tuple[float, ...]:
        vec = tuple(float(x) for x in vector)
        if len(vec) != self.dim:
            raise ValueError(
                f"dimension mismatch: expected {self.dim}, got {len(vec)}"
            )
        return vec

    def __len__(self) -> int:
        return len(self._vectors)

    def __contains__(self, id: Hashable) -> bool:
        return id in self._vectors

    def get(self, id: Hashable) -> tuple[float, ...] | None:
        return self._vectors.get(id)
