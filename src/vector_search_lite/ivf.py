"""IVF (inverted file) approximate index with k-means training.

The vector space is partitioned into ``nlist`` Voronoi cells by a
deterministic, seeded k-means run. Each cell owns an inverted list of
the ids assigned to it. Search ranks centroids by distance to the
query, probes the ``nprobe`` nearest lists, and scans those lists
exactly. ``nprobe == nlist`` therefore degenerates to exact search,
which the test suite uses as an oracle.

Training semantics:

- ``train(vectors)`` fits centroids on the given vectors (or on the
  live stored vectors when called without arguments).
- ``add`` before training buffers entries; the first ``search`` (or an
  explicit ``train()``) trains on the buffered entries. Adding after
  training assigns the entry to its nearest centroid immediately.
- If fewer vectors than ``nlist`` are available, the effective number
  of lists shrinks to the vector count.
- K-means uses k-means++ style seeded initialization, assignment by
  the index metric, mean centroids (re-normalized for cosine, i.e.
  spherical k-means), deterministic empty-cluster repair (the point
  farthest from its centroid becomes the new centroid), and stops
  when assignments stop changing or ``max_iter`` is reached.

Deletes are tombstones (excluded from search immediately);
``compact`` drops them and retrains. Filtered search applies the
filter during the probed-list scan, so with ``nprobe < nlist`` the
result is the exact filtered top-k *within the probed lists*.
"""

from __future__ import annotations

import random
from typing import Any, Hashable, Iterable, Sequence

from .distances import distance, validate_metric
from .filters import FilterSpec, matches_filter, validate_filter
from .stats import IndexStats, estimate_memory, metadata_bytes
from .types import SearchResult
from .validation import (
    mean_vector,
    normalize,
    validate_dim,
    validate_k,
    validate_metadata,
    validate_vector,
)


class IVFIndex:
    """Approximate index: k-means partitions + inverted lists.

    Parameters
    ----------
    dim:
        Vector dimensionality.
    metric:
        One of ``"cosine"``, ``"ip"``, ``"l2"``.
    nlist:
        Number of inverted lists (k-means clusters) to train.
    nprobe:
        Default number of lists probed per search. Must be >= 1;
        values above the effective ``nlist`` are clamped.
    seed:
        Seed for k-means initialization (fully deterministic builds).
    max_iter:
        Maximum k-means iterations.

    Duplicate-id policy: ``add`` is an upsert; ``update`` raises
    ``KeyError`` for a missing id.
    """

    index_type = "ivf"

    def __init__(
        self,
        dim: int,
        metric: str = "cosine",
        nlist: int = 16,
        nprobe: int = 4,
        seed: int | None = 42,
        max_iter: int = 50,
    ) -> None:
        self.dim = validate_dim(dim)
        self.metric = validate_metric(metric)
        if not isinstance(nlist, int) or isinstance(nlist, bool) or nlist < 1:
            raise ValueError("nlist must be a positive int")
        if not isinstance(nprobe, int) or isinstance(nprobe, bool) or nprobe < 1:
            raise ValueError("nprobe must be a positive int")
        if max_iter < 1:
            raise ValueError("max_iter must be >= 1")
        self.nlist = nlist
        self.nprobe = nprobe
        self.seed = seed
        self.max_iter = max_iter
        self._vectors: dict[Hashable, tuple[float, ...]] = {}
        self._metadata: dict[Hashable, dict[str, Any]] = {}
        self._tombstones: set[Hashable] = set()
        self._centroids: list[tuple[float, ...]] | None = None
        self._lists: list[list[Hashable]] = []
        self._assignment: dict[Hashable, int] = {}
        self._train_iterations = 0

    # -- training -------------------------------------------------------
    @property
    def trained(self) -> bool:
        return self._centroids is not None

    @property
    def effective_nlist(self) -> int:
        return len(self._centroids) if self._centroids else 0

    @property
    def centroids(self) -> list[tuple[float, ...]]:
        """Trained centroids (empty list before training)."""
        return list(self._centroids) if self._centroids else []

    def train(self, vectors: Iterable[Sequence[float]] | None = None) -> int:
        """Train centroids; returns the effective number of lists.

        With no argument, trains on the live stored vectors. Raises
        ``ValueError`` when there is nothing to train on. After
        training, every live entry is (re)assigned to its nearest list.
        """
        if vectors is None:
            training = [vec for _, vec, _ in self.entries()]
        else:
            training = [validate_vector(v, self.dim) for v in vectors]
        if not training:
            raise ValueError("cannot train IVF index on zero vectors")
        k = min(self.nlist, len(training))
        centroids = self._kmeans(training, k)
        self._centroids = centroids
        self._rebuild_lists()
        return len(centroids)

    def _kmeans(
        self, vectors: list[tuple[float, ...]], k: int
    ) -> list[tuple[float, ...]]:
        rng = random.Random(self.seed)
        centroids = self._init_centroids(vectors, k, rng)
        assignments: list[int] | None = None
        for iteration in range(self.max_iter):
            self._train_iterations = iteration + 1
            new_assignments = [self._nearest_centroid(vec, centroids) for vec in vectors]
            if new_assignments == assignments:
                break
            assignments = new_assignments
            centroids = self._recompute_centroids(vectors, assignments, centroids)
        return centroids

    def _init_centroids(
        self, vectors: list[tuple[float, ...]], k: int, rng: random.Random
    ) -> list[tuple[float, ...]]:
        # k-means++ style: first centroid uniform, later ones sampled
        # with probability proportional to squared distance to the
        # nearest already-chosen centroid. All draws come from the
        # seeded RNG, so training is reproducible.
        first = vectors[rng.randrange(len(vectors))]
        centroids = [first]
        while len(centroids) < k:
            weights = []
            for vec in vectors:
                nearest = min(self._dist(vec, c) for c in centroids)
                weights.append(nearest * nearest)
            total = sum(weights)
            if total <= 0.0:
                # All points coincide with chosen centroids; take the
                # next vector deterministically.
                centroids.append(vectors[len(centroids) % len(vectors)])
                continue
            pick = rng.random() * total
            cumulative = 0.0
            chosen = vectors[-1]
            for vec, weight in zip(vectors, weights):
                cumulative += weight
                if cumulative >= pick:
                    chosen = vec
                    break
            centroids.append(chosen)
        return centroids

    def _recompute_centroids(
        self,
        vectors: list[tuple[float, ...]],
        assignments: list[int],
        old: list[tuple[float, ...]],
    ) -> list[tuple[float, ...]]:
        k = len(old)
        groups: list[list[tuple[float, ...]]] = [[] for _ in range(k)]
        for vec, cluster in zip(vectors, assignments):
            groups[cluster].append(vec)
        centroids: list[tuple[float, ...]] = []
        for cluster, group in enumerate(groups):
            if group:
                centroid = mean_vector(group, self.dim)
                if self.metric == "cosine":
                    centroid = normalize(centroid)
                centroids.append(centroid)
            else:
                # Empty cluster: reseed at the point farthest from its
                # own centroid (deterministic repair).
                farthest = max(
                    vectors,
                    key=lambda v: self._dist(v, old[self._nearest_centroid(v, old)]),
                )
                centroids.append(farthest)
        return centroids

    def _nearest_centroid(
        self, vec: tuple[float, ...], centroids: list[tuple[float, ...]]
    ) -> int:
        best_index = 0
        best_distance = self._dist(vec, centroids[0])
        for index in range(1, len(centroids)):
            d = self._dist(vec, centroids[index])
            if d < best_distance:
                best_index, best_distance = index, d
        return best_index

    def _rebuild_lists(self) -> None:
        assert self._centroids is not None
        self._lists = [[] for _ in self._centroids]
        self._assignment = {}
        for vid, vec in self._vectors.items():
            if vid in self._tombstones:
                continue
            cluster = self._nearest_centroid(vec, self._centroids)
            self._assignment[vid] = cluster
            self._lists[cluster].append(vid)

    # -- mutation ---------------------------------------------------------
    def add(
        self,
        id: Hashable,
        vector: Sequence[float],
        metadata: dict[str, Any] | None = None,
    ) -> None:
        """Add (or replace) one vector, assigning it to a list if trained."""
        vec = validate_vector(vector, self.dim)
        self._vectors[id] = vec
        self._metadata[id] = validate_metadata(metadata)
        self._tombstones.discard(id)
        if self._centroids is not None:
            self._detach(id)
            cluster = self._nearest_centroid(vec, self._centroids)
            self._assignment[id] = cluster
            self._lists[cluster].append(id)

    def add_many(
        self,
        items: Iterable[tuple[Hashable, Sequence[float]]]
        | Iterable[tuple[Hashable, Sequence[float], dict[str, Any] | None]],
    ) -> int:
        """Add many items in order; returns how many were processed."""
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
        """Replace a live id's vector (reassigned to its nearest list).

        Raises ``KeyError`` if the id is missing or tombstoned. When
        ``metadata`` is ``None`` the existing metadata is kept.
        """
        if id not in self._vectors or id in self._tombstones:
            raise KeyError(f"cannot update missing id: {id!r}")
        kept = dict(self._metadata.get(id, {})) if metadata is None else metadata
        self.add(id, vector, kept)

    def delete(self, id: Hashable) -> bool:
        """Tombstone-delete one id; returns True if a live entry was deleted."""
        if id in self._vectors and id not in self._tombstones:
            self._tombstones.add(id)
            self._detach(id)
            return True
        return False

    def remove(self, id: Hashable) -> bool:
        """Physically remove one id; returns True if it existed."""
        if id not in self._vectors:
            return False
        self._detach(id)
        del self._vectors[id]
        self._metadata.pop(id, None)
        self._tombstones.discard(id)
        return True

    def compact(self) -> int:
        """Drop tombstones and retrain; returns how many were dropped.

        Retraining replays the deterministic k-means on the live
        vectors, so the compacted index matches a freshly trained
        index over the same entries.
        """
        dropped = len(self._tombstones)
        for id in list(self._tombstones):
            self._vectors.pop(id, None)
            self._metadata.pop(id, None)
            self._assignment.pop(id, None)
        self._tombstones.clear()
        if self._centroids is not None and self._vectors:
            self.train()
        elif self._centroids is not None:
            self._centroids = None
            self._lists = []
            self._assignment = {}
        return dropped

    def _detach(self, id: Hashable) -> None:
        cluster = self._assignment.pop(id, None)
        if cluster is not None and cluster < len(self._lists):
            if id in self._lists[cluster]:
                self._lists[cluster].remove(id)

    # -- query ------------------------------------------------------------
    def search(
        self,
        query: Sequence[float],
        k: int = 10,
        nprobe: int | None = None,
        filter: FilterSpec = None,
    ) -> list[SearchResult]:
        """Return up to ``k`` approximate nearest neighbours, nearest first.

        Probes the ``nprobe`` lists whose centroids are closest to the
        query (default: the index's ``nprobe``) and scans them exactly.
        ``filter`` is applied during that scan. An untrained index
        with live entries trains itself on first search; an empty
        index returns ``[]``.
        """
        validate_k(k)
        validate_filter(filter)
        if nprobe is not None and (not isinstance(nprobe, int) or isinstance(nprobe, bool) or nprobe < 1):
            raise ValueError("nprobe must be a positive int")
        q = validate_vector(query, self.dim, what="query")
        if len(self) == 0:
            return []
        if self._centroids is None:
            self.train()
        assert self._centroids is not None
        probe_count = min(nprobe if nprobe is not None else self.nprobe, len(self._centroids))
        ranked = sorted(
            range(len(self._centroids)),
            key=lambda c: self._dist(q, self._centroids[c]),
        )
        scored: list[SearchResult] = []
        for cluster in ranked[:probe_count]:
            for vid in self._lists[cluster]:
                if vid in self._tombstones:
                    continue
                meta = self._metadata.get(vid, {})
                if not matches_filter(meta, filter):
                    continue
                scored.append(
                    SearchResult(
                        id=vid,
                        distance=self._dist(q, self._vectors[vid]),
                        metadata=dict(meta),
                    )
                )
        scored.sort(key=lambda r: (r.distance, str(r.id)))
        return scored[:k]

    def search_many(
        self,
        queries: Iterable[Sequence[float]],
        k: int = 10,
        nprobe: int | None = None,
        filter: FilterSpec = None,
    ) -> list[list[SearchResult]]:
        """Run ``search`` for each query; one result list per query, in order."""
        validate_k(k)
        validate_filter(filter)
        return [self.search(q, k=k, nprobe=nprobe, filter=filter) for q in queries]

    def list_sizes(self) -> list[int]:
        """Live size of each inverted list (empty before training)."""
        return [len(lst) for lst in self._lists]

    # -- introspection ------------------------------------------------------
    def stats(self) -> IndexStats:
        """Size, tombstones, list shape and deterministic memory estimate."""
        meta_total = sum(metadata_bytes(m) for m in self._metadata.values())
        sizes = self.list_sizes()
        return IndexStats(
            index_type=self.index_type,
            size=len(self),
            tombstones=len(self._tombstones),
            dim=self.dim,
            metric=self.metric,
            memory_estimate_bytes=estimate_memory(
                stored_entries=len(self._vectors),
                dim=self.dim,
                metadata_total_bytes=meta_total,
                centroids=len(self._centroids) if self._centroids else 0,
            ),
            extra={
                "stored_entries": len(self._vectors),
                "trained": self.trained,
                "nlist": self.nlist,
                "effective_nlist": self.effective_nlist,
                "nprobe": self.nprobe,
                "list_sizes": sizes,
                "empty_lists": sum(1 for s in sizes if s == 0),
                "train_iterations": self._train_iterations,
            },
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

    # -- persistence --------------------------------------------------------
    def save(self, path: str) -> None:
        """Save live entries, config and centroids to JSON."""
        from .persistence import save_index

        save_index(self, path)

    @classmethod
    def load(cls, path: str) -> "IVFIndex":
        """Load an index saved by ``save``; the file must hold this type."""
        from .persistence import load_index

        index = load_index(path)
        if not isinstance(index, cls):
            raise ValueError(f"file holds a {index.index_type} index, not {cls.index_type}")
        return index

    def _restore_centroids(self, centroids: list[tuple[float, ...]]) -> None:
        """Restore saved centroids and rebuild list assignments (load path)."""
        self._centroids = [validate_vector(c, self.dim) for c in centroids]
        self._rebuild_lists()

    # -- helpers --------------------------------------------------------------
    def _dist(self, a: Sequence[float], b: Sequence[float]) -> float:
        return distance(a, b, self.metric)

    def __len__(self) -> int:
        return len(self._vectors) - len(self._tombstones)

    def __contains__(self, id: Hashable) -> bool:
        return id in self._vectors and id not in self._tombstones

    def get(self, id: Hashable) -> tuple[float, ...] | None:
        if id in self._tombstones:
            return None
        return self._vectors.get(id)
