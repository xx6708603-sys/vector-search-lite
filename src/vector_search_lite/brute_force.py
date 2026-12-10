"""Exact brute-force k-nearest-neighbour index.

The exact index doubles as the correctness reference for every
approximate index in this package: filtered search, tombstone deletes
and persistence round-trips are all tested against it.
"""

from __future__ import annotations

from typing import Any, Hashable, Iterable, Sequence

from .distances import distance, validate_metric
from .filters import FilterSpec, matches_filter, validate_filter
from .stats import IndexStats, estimate_memory, metadata_bytes
from .types import SearchResult
from .validation import validate_dim, validate_k, validate_metadata, validate_vector


class BruteForceIndex:
    """Exact kNN by scanning every stored vector.

    Parameters
    ----------
    dim:
        Vector dimensionality. Every added vector and every query
        must have exactly this length.
    metric:
        One of ``"cosine"``, ``"ip"``, ``"l2"``.

    Duplicate-id policy: ``add`` is an upsert — re-adding an existing
    id replaces its vector and metadata. ``update`` is stricter and
    raises ``KeyError`` when the id is not currently live.

    Deletes: ``delete`` writes a tombstone (the entry stops being
    searchable immediately but its storage is reclaimed only by
    ``compact``). ``remove`` is the original physical delete kept for
    backward compatibility; both return ``True`` when a live entry
    was removed.
    """

    index_type = "brute_force"

    def __init__(self, dim: int, metric: str = "cosine") -> None:
        self.dim = validate_dim(dim)
        self.metric = validate_metric(metric)
        self._vectors: dict[Hashable, tuple[float, ...]] = {}
        self._metadata: dict[Hashable, dict[str, Any]] = {}
        self._tombstones: set[Hashable] = set()

    # -- mutation -----------------------------------------------------
    def add(
        self,
        id: Hashable,
        vector: Sequence[float],
        metadata: dict[str, Any] | None = None,
    ) -> None:
        """Add (or replace) one vector. Re-adding a tombstoned id revives it."""
        vec = validate_vector(vector, self.dim)
        self._vectors[id] = vec
        self._metadata[id] = validate_metadata(metadata)
        self._tombstones.discard(id)

    def add_many(
        self,
        items: Iterable[tuple[Hashable, Sequence[float]]]
        | Iterable[tuple[Hashable, Sequence[float], dict[str, Any] | None]],
    ) -> int:
        """Add many items; returns how many items were processed.

        Each item is ``(id, vector)`` or ``(id, vector, metadata)``.
        Items are applied in order, so a later duplicate id replaces an
        earlier one. If an item is invalid, earlier items stay added
        and the error propagates.
        """
        count = 0
        for item in items:
            if len(item) == 2:  # type: ignore[arg-type]
                id_, vec = item  # type: ignore[misc]
                self.add(id_, vec)
            elif len(item) == 3:  # type: ignore[arg-type]
                id_, vec, meta = item  # type: ignore[misc]
                self.add(id_, vec, meta)
            else:
                raise ValueError(f"add_many items must have 2 or 3 elements, got {len(item)}")  # type: ignore[arg-type]
            count += 1
        return count

    def update(
        self,
        id: Hashable,
        vector: Sequence[float],
        metadata: dict[str, Any] | None = None,
    ) -> None:
        """Replace the vector (and metadata) of a live id.

        Raises ``KeyError`` if ``id`` is missing or tombstoned; use
        ``add`` for upsert semantics. When ``metadata`` is ``None`` the
        existing metadata is kept.
        """
        if id not in self._vectors or id in self._tombstones:
            raise KeyError(f"cannot update missing id: {id!r}")
        vec = validate_vector(vector, self.dim)
        self._vectors[id] = vec
        if metadata is not None:
            self._metadata[id] = validate_metadata(metadata)

    def delete(self, id: Hashable) -> bool:
        """Tombstone-delete one id. Returns True if a live entry was deleted.

        The entry is excluded from search, ``len`` and ``in`` checks
        immediately; its storage is reclaimed by ``compact``.
        """
        if id in self._vectors and id not in self._tombstones:
            self._tombstones.add(id)
            return True
        return False

    def remove(self, id: Hashable) -> bool:
        """Physically remove one id (original v0.1 behaviour)."""
        if id in self._vectors:
            del self._vectors[id]
            self._metadata.pop(id, None)
            self._tombstones.discard(id)
            return True
        return False

    def compact(self) -> int:
        """Physically drop all tombstoned entries; returns how many were dropped."""
        dropped = 0
        for id in list(self._tombstones):
            if self._vectors.pop(id, None) is not None:
                dropped += 1
            self._metadata.pop(id, None)
        self._tombstones.clear()
        return dropped

    # -- query --------------------------------------------------------
    def search(
        self,
        query: Sequence[float],
        k: int = 10,
        filter: FilterSpec = None,
    ) -> list[SearchResult]:
        """Return the ``k`` closest live vectors, nearest first.

        If ``k`` exceeds the live index size, all matching vectors are
        returned. An empty index returns an empty list. ``filter`` is
        a metadata filter spec (see ``filters`` module); filtering is
        exact because it is applied during the scan.
        """
        validate_k(k)
        validate_filter(filter)
        q = validate_vector(query, self.dim, what="query")
        scored = [
            SearchResult(
                id=vid,
                distance=distance(q, vec, self.metric),
                metadata=dict(self._metadata.get(vid, {})),
            )
            for vid, vec in self._vectors.items()
            if vid not in self._tombstones
            and matches_filter(self._metadata.get(vid, {}), filter)
        ]
        scored.sort(key=lambda r: (r.distance, str(r.id)))
        return scored[:k]

    def search_many(
        self,
        queries: Iterable[Sequence[float]],
        k: int = 10,
        filter: FilterSpec = None,
    ) -> list[list[SearchResult]]:
        """Run ``search`` for each query; one result list per query, in order."""
        validate_k(k)
        validate_filter(filter)
        return [self.search(q, k=k, filter=filter) for q in queries]

    # -- introspection --------------------------------------------------
    def stats(self) -> IndexStats:
        """Size, tombstone count and deterministic memory estimate."""
        stored = len(self._vectors)
        meta_total = sum(metadata_bytes(m) for m in self._metadata.values())
        return IndexStats(
            index_type=self.index_type,
            size=len(self),
            tombstones=len(self._tombstones),
            dim=self.dim,
            metric=self.metric,
            memory_estimate_bytes=estimate_memory(
                stored_entries=stored, dim=self.dim, metadata_total_bytes=meta_total
            ),
            extra={"stored_entries": stored},
        )

    def ids(self) -> list[Hashable]:
        """Live ids in insertion order."""
        return [vid for vid in self._vectors if vid not in self._tombstones]

    def get_metadata(self, id: Hashable) -> dict[str, Any] | None:
        """Metadata of a live id, or ``None`` if missing/tombstoned."""
        if id in self._vectors and id not in self._tombstones:
            return dict(self._metadata.get(id, {}))
        return None

    def entries(self) -> list[tuple[Hashable, tuple[float, ...], dict[str, Any]]]:
        """Live ``(id, vector, metadata)`` triples in insertion order."""
        return [
            (vid, vec, dict(self._metadata.get(vid, {})))
            for vid, vec in self._vectors.items()
            if vid not in self._tombstones
        ]

    # -- persistence ----------------------------------------------------
    def save(self, path: str) -> None:
        """Save live entries + config to a JSON file (see ``persistence``)."""
        from .persistence import save_index

        save_index(self, path)

    @classmethod
    def load(cls, path: str) -> "BruteForceIndex":
        """Load an index saved by ``save``; the file must hold this type."""
        from .persistence import load_index

        index = load_index(path)
        if not isinstance(index, cls):
            raise ValueError(f"file holds a {index.index_type} index, not {cls.index_type}")
        return index

    # -- helpers ------------------------------------------------------
    def _validate(self, vector: Sequence[float]) -> tuple[float, ...]:
        return validate_vector(vector, self.dim)

    def __len__(self) -> int:
        return len(self._vectors) - len(self._tombstones)

    def __contains__(self, id: Hashable) -> bool:
        return id in self._vectors and id not in self._tombstones

    def get(self, id: Hashable) -> tuple[float, ...] | None:
        if id in self._tombstones:
            return None
        return self._vectors.get(id)
