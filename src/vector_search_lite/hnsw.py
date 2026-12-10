"""HNSW (Hierarchical Navigable Small World) approximate index.

Pure-Python implementation of Malkov & Yashunin (2016) with:
- multi-layer proximity graph,
- ``M`` max neighbours per node per layer (``2*M`` on layer 0),
- ``ef_construction`` candidate pool during insertion,
- ``ef_search`` candidate pool during queries,
- incremental insertion (no rebuild needed).
"""

from __future__ import annotations

import heapq
import math
import random
from dataclasses import dataclass, field
from typing import Any, Hashable, Iterable, Sequence

from .distances import distance, validate_metric
from .filters import FilterSpec, matches_filter, validate_filter
from .stats import IndexStats, estimate_memory, metadata_bytes
from .types import SearchResult
from .validation import validate_dim, validate_k, validate_metadata, validate_vector


@dataclass
class _Node:
    id: Hashable
    vector: tuple[float, ...]
    metadata: dict[str, Any]
    level: int
    neighbors: list[list[Hashable]] = field(default_factory=list)


class HNSWIndex:
    """Approximate nearest-neighbour index based on HNSW.

    Parameters
    ----------
    dim:
        Vector dimensionality.
    metric:
        One of ``"cosine"``, ``"ip"``, ``"l2"``.
    M:
        Maximum number of neighbours per node per layer.
        Layer 0 allows ``2 * M``.
    ef_construction:
        Size of the dynamic candidate list during insertion.
        Larger values build a better graph at higher build cost.
    ef_search:
        Default size of the candidate list during search.
        Can be overridden per query.
    seed:
        Seed for level assignment, for reproducible builds.

    Duplicate-id policy: ``add`` is an upsert (re-adding an id
    replaces and re-links it); ``update`` raises ``KeyError`` for a
    missing id. ``delete`` tombstones a node: it stays in the graph
    for traversal but is never returned, and ``compact`` rebuilds the
    graph from live entries only. Filtered search (``filter=...``)
    falls back to an exact scan over live entries, guaranteeing the
    same results as ``BruteForceIndex`` with the same filter; the
    graph accelerates unfiltered search.
    """

    index_type = "hnsw"

    def __init__(
        self,
        dim: int,
        metric: str = "cosine",
        M: int = 16,
        ef_construction: int = 200,
        ef_search: int = 50,
        seed: int | None = 42,
    ) -> None:
        self.dim = validate_dim(dim)
        if M < 2:
            raise ValueError("M must be at least 2")
        if ef_construction < 1 or ef_search < 1:
            raise ValueError("ef_construction and ef_search must be >= 1")
        self.metric = validate_metric(metric)
        self.M = M
        self.ef_construction = ef_construction
        self.ef_search = ef_search
        self.seed = seed
        self._mL = 1.0 / math.log(M)
        self._rng = random.Random(seed)
        self._nodes: dict[Hashable, _Node] = {}
        self._entry_point: Hashable | None = None
        self._max_level = -1
        self._tombstones: set[Hashable] = set()

    # -- mutation -----------------------------------------------------
    def add(
        self,
        id: Hashable,
        vector: Sequence[float],
        metadata: dict[str, Any] | None = None,
    ) -> None:
        """Insert one vector. Re-adding an id replaces its vector/metadata
        and re-links it (simple approach: remove links, then insert)."""
        vec = self._validate(vector)
        self._tombstones.discard(id)
        if id in self._nodes:
            self._unlink(id)
            del self._nodes[id]
            if self._entry_point == id:
                self._entry_point = None
                self._max_level = -1
                for node in self._nodes.values():
                    if node.level > self._max_level:
                        self._max_level = node.level
                        self._entry_point = node.id

        level = self._random_level()
        node = _Node(
            id=id,
            vector=vec,
            metadata=validate_metadata(metadata),
            level=level,
            neighbors=[[] for _ in range(level + 1)],
        )
        self._nodes[id] = node

        if self._entry_point is None:
            self._entry_point = id
            self._max_level = level
            return

        entry = self._entry_point
        # Greedy descent through layers above the new node's level.
        for layer in range(self._max_level, level, -1):
            entry = self._greedy_closest(vec, entry, layer)

        # Connect on every layer the new node participates in.
        for layer in range(min(level, self._max_level), -1, -1):
            candidates = self._search_layer(
                vec, [entry], ef=self.ef_construction, layer=layer
            )
            selected = self._select_neighbors(candidates, self._max_neighbors(layer))
            node.neighbors[layer] = list(selected)
            for neighbor_id in selected:
                neighbor = self._nodes[neighbor_id]
                # Ensure neighbour has a slot for this layer.
                while len(neighbor.neighbors) <= layer:
                    neighbor.neighbors.append([])
                if id not in neighbor.neighbors[layer]:
                    neighbor.neighbors[layer].append(id)
                # Prune if over capacity.
                limit = self._max_neighbors(layer)
                if len(neighbor.neighbors[layer]) > limit:
                    scored = [
                        (self._dist(neighbor.vector, self._nodes[n].vector), n)
                        for n in neighbor.neighbors[layer]
                    ]
                    scored.sort(key=lambda t: t[0])
                    neighbor.neighbors[layer] = [n for _, n in scored[:limit]]
            if candidates:
                entry = min(candidates, key=lambda c: c[0])[1]

        if level > self._max_level:
            self._max_level = level
            self._entry_point = id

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
        """Replace a live id's vector (re-linked). Raises KeyError if missing.

        When ``metadata`` is ``None`` the existing metadata is kept.
        """
        if id not in self._nodes or id in self._tombstones:
            raise KeyError(f"cannot update missing id: {id!r}")
        kept = dict(self._nodes[id].metadata) if metadata is None else metadata
        self.add(id, vector, kept)

    def delete(self, id: Hashable) -> bool:
        """Tombstone-delete one id; returns True if a live entry was deleted.

        The node remains in the graph for traversal (removing it could
        disconnect neighbours) but is never returned by search.
        ``compact`` rebuilds the graph without tombstoned nodes.
        """
        if id in self._nodes and id not in self._tombstones:
            self._tombstones.add(id)
            return True
        return False

    def remove(self, id: Hashable) -> bool:
        """Physically unlink and remove one id; returns True if it existed."""
        if id not in self._nodes:
            return False
        self._unlink(id)
        del self._nodes[id]
        self._tombstones.discard(id)
        if self._entry_point == id:
            self._entry_point = None
            self._max_level = -1
            for node in self._nodes.values():
                if node.level > self._max_level:
                    self._max_level = node.level
                    self._entry_point = node.id
        return True

    def compact(self) -> int:
        """Rebuild the graph from live entries; returns tombstones dropped.

        The rebuild replays live entries in insertion order with the
        original seed, so the compacted index behaves exactly like a
        freshly built index over the same entries.
        """
        dropped = len(self._tombstones)
        live = self.entries()
        fresh = HNSWIndex(
            dim=self.dim,
            metric=self.metric,
            M=self.M,
            ef_construction=self.ef_construction,
            ef_search=self.ef_search,
            seed=self.seed,
        )
        for vid, vec, meta in live:
            fresh.add(vid, vec, meta)
        self._nodes = fresh._nodes
        self._entry_point = fresh._entry_point
        self._max_level = fresh._max_level
        self._rng = fresh._rng
        self._tombstones = set()
        return dropped

    # -- query --------------------------------------------------------
    def search(
        self,
        query: Sequence[float],
        k: int = 10,
        ef_search: int | None = None,
        filter: FilterSpec = None,
    ) -> list[SearchResult]:
        """Return up to ``k`` approximate nearest neighbours, nearest first.

        Tombstoned nodes may be traversed but are never returned.
        With ``filter`` set, search falls back to an exact scan over
        live entries (filter applied during the scan), guaranteeing
        the same results as ``BruteForceIndex`` with the same filter.
        """
        validate_k(k)
        validate_filter(filter)
        if ef_search is not None and ef_search < 1:
            raise ValueError("ef_search must be >= 1")
        q = validate_vector(query, self.dim, what="query")
        if len(self) == 0 or self._entry_point is None:
            return []
        if filter is not None:
            return self._exact_filtered_search(q, k, filter)
        ef = max(ef_search if ef_search is not None else self.ef_search, k)
        # Widen the candidate pool so tombstones cannot starve results.
        ef += len(self._tombstones)
        entry = self._entry_point
        for layer in range(self._max_level, 0, -1):
            entry = self._greedy_closest(q, entry, layer)
        candidates = self._search_layer(q, [entry], ef=ef, layer=0)
        candidates.sort(key=lambda c: c[0])
        results = [
            SearchResult(
                id=nid,
                distance=dist,
                metadata=dict(self._nodes[nid].metadata),
            )
            for dist, nid in candidates
            if nid not in self._tombstones
        ]
        return results[:k]

    def _exact_filtered_search(
        self, q: tuple[float, ...], k: int, filter: FilterSpec
    ) -> list[SearchResult]:
        scored = [
            SearchResult(
                id=node.id,
                distance=self._dist(q, node.vector),
                metadata=dict(node.metadata),
            )
            for node in self._nodes.values()
            if node.id not in self._tombstones and matches_filter(node.metadata, filter)
        ]
        scored.sort(key=lambda r: (r.distance, str(r.id)))
        return scored[:k]

    def search_many(
        self,
        queries: Iterable[Sequence[float]],
        k: int = 10,
        ef_search: int | None = None,
        filter: FilterSpec = None,
    ) -> list[list[SearchResult]]:
        """Run ``search`` for each query; one result list per query, in order."""
        validate_k(k)
        validate_filter(filter)
        return [self.search(q, k=k, ef_search=ef_search, filter=filter) for q in queries]

    # -- introspection --------------------------------------------------
    def stats(self) -> IndexStats:
        """Size, tombstones, graph shape and deterministic memory estimate."""
        edges = sum(len(layer) for node in self._nodes.values() for layer in node.neighbors)
        meta_total = sum(metadata_bytes(n.metadata) for n in self._nodes.values())
        return IndexStats(
            index_type=self.index_type,
            size=len(self),
            tombstones=len(self._tombstones),
            dim=self.dim,
            metric=self.metric,
            memory_estimate_bytes=estimate_memory(
                stored_entries=len(self._nodes),
                dim=self.dim,
                metadata_total_bytes=meta_total,
                edges=edges,
            ),
            extra={
                "stored_entries": len(self._nodes),
                "edges": edges,
                "max_level": self._max_level,
                "M": self.M,
                "ef_construction": self.ef_construction,
                "ef_search": self.ef_search,
            },
        )

    def ids(self) -> list[Hashable]:
        """Live ids in insertion order."""
        return [nid for nid in self._nodes if nid not in self._tombstones]

    def get_metadata(self, id: Hashable) -> dict[str, Any] | None:
        """Metadata of a live id, or ``None`` if missing/tombstoned."""
        node = self._nodes.get(id)
        if node is None or id in self._tombstones:
            return None
        return dict(node.metadata)

    def entries(self) -> list[tuple[Hashable, tuple[float, ...], dict[str, Any]]]:
        """Live ``(id, vector, metadata)`` triples in insertion order."""
        return [
            (node.id, node.vector, dict(node.metadata))
            for node in self._nodes.values()
            if node.id not in self._tombstones
        ]

    # -- persistence ----------------------------------------------------
    def save(self, path: str) -> None:
        """Save live entries + config to JSON; load rebuilds the graph."""
        from .persistence import save_index

        save_index(self, path)

    @classmethod
    def load(cls, path: str) -> "HNSWIndex":
        """Load an index saved by ``save``; the file must hold this type."""
        from .persistence import load_index

        index = load_index(path)
        if not isinstance(index, cls):
            raise ValueError(f"file holds a {index.index_type} index, not {cls.index_type}")
        return index

    # -- internals ----------------------------------------------------
    def _validate(self, vector: Sequence[float]) -> tuple[float, ...]:
        return validate_vector(vector, self.dim)

    def _dist(self, a: Sequence[float], b: Sequence[float]) -> float:
        return distance(a, b, self.metric)

    def _max_neighbors(self, layer: int) -> int:
        return 2 * self.M if layer == 0 else self.M

    def _random_level(self) -> int:
        # Avoid log(0).
        r = max(self._rng.random(), 1e-12)
        return int(-math.log(r) * self._mL)

    def _unlink(self, id: Hashable) -> None:
        node = self._nodes[id]
        for layer, neighbors in enumerate(node.neighbors):
            for nid in neighbors:
                if nid in self._nodes:
                    lst = self._nodes[nid].neighbors[layer]
                    if id in lst:
                        lst.remove(id)

    def _greedy_closest(
        self, query: tuple[float, ...], entry: Hashable, layer: int
    ) -> Hashable:
        best = entry
        best_dist = self._dist(query, self._nodes[best].vector)
        improved = True
        while improved:
            improved = False
            for nid in self._nodes[best].neighbors[layer] if layer < len(
                self._nodes[best].neighbors
            ) else []:
                d = self._dist(query, self._nodes[nid].vector)
                if d < best_dist:
                    best, best_dist = nid, d
                    improved = True
        return best

    def _search_layer(
        self,
        query: tuple[float, ...],
        entry_points: list[Hashable],
        ef: int,
        layer: int,
    ) -> list[tuple[float, Hashable]]:
        """Best-first search on one layer; returns (distance, id) pairs."""
        visited: set[Hashable] = set()
        # candidate min-heap by distance; result max-heap via negated dist
        candidates: list[tuple[float, int, Hashable]] = []
        results: list[tuple[float, int, Hashable]] = []  # (-dist, counter, id)
        counter = 0
        for ep in entry_points:
            if ep not in self._nodes:
                continue
            d = self._dist(query, self._nodes[ep].vector)
            visited.add(ep)
            heapq.heappush(candidates, (d, counter, ep))
            heapq.heappush(results, (-d, counter, ep))
            counter += 1

        while candidates:
            dist_c, _, cid = heapq.heappop(candidates)
            worst = -results[0][0] if results else float("inf")
            if dist_c > worst and len(results) >= ef:
                break
            node = self._nodes[cid]
            neighbors = node.neighbors[layer] if layer < len(node.neighbors) else []
            for nid in neighbors:
                if nid in visited or nid not in self._nodes:
                    continue
                visited.add(nid)
                d = self._dist(query, self._nodes[nid].vector)
                worst = -results[0][0] if results else float("inf")
                if len(results) < ef or d < worst:
                    heapq.heappush(candidates, (d, counter, nid))
                    heapq.heappush(results, (-d, counter, nid))
                    counter += 1
                    if len(results) > ef:
                        heapq.heappop(results)
        return [(-neg_d, nid) for neg_d, _, nid in results]

    def _select_neighbors(
        self, candidates: list[tuple[float, Hashable]], limit: int
    ) -> list[Hashable]:
        """Simple heuristic: keep the ``limit`` closest candidates."""
        ordered = sorted(candidates, key=lambda c: c[0])
        return [nid for _, nid in ordered[:limit]]

    # -- helpers ------------------------------------------------------
    def __len__(self) -> int:
        return len(self._nodes) - len(self._tombstones)

    def __contains__(self, id: Hashable) -> bool:
        return id in self._nodes and id not in self._tombstones

    @property
    def max_level(self) -> int:
        return self._max_level

    def get(self, id: Hashable) -> tuple[float, ...] | None:
        if id in self._tombstones:
            return None
        node = self._nodes.get(id)
        return node.vector if node else None
