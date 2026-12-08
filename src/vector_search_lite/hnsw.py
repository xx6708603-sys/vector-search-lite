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
from .types import SearchResult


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
    """

    def __init__(
        self,
        dim: int,
        metric: str = "cosine",
        M: int = 16,
        ef_construction: int = 200,
        ef_search: int = 50,
        seed: int | None = 42,
    ) -> None:
        if dim <= 0:
            raise ValueError("dim must be positive")
        if M < 2:
            raise ValueError("M must be at least 2")
        if ef_construction < 1 or ef_search < 1:
            raise ValueError("ef_construction and ef_search must be >= 1")
        self.dim = dim
        self.metric = validate_metric(metric)
        self.M = M
        self.ef_construction = ef_construction
        self.ef_search = ef_search
        self._mL = 1.0 / math.log(M)
        self._rng = random.Random(seed)
        self._nodes: dict[Hashable, _Node] = {}
        self._entry_point: Hashable | None = None
        self._max_level = -1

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
            metadata=dict(metadata) if metadata else {},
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
    ) -> None:
        for item in items:
            if len(item) == 2:  # type: ignore[arg-type]
                id_, vec = item  # type: ignore[misc]
                self.add(id_, vec)
            else:
                id_, vec, meta = item  # type: ignore[misc]
                self.add(id_, vec, meta)

    # -- query --------------------------------------------------------
    def search(
        self,
        query: Sequence[float],
        k: int = 10,
        ef_search: int | None = None,
    ) -> list[SearchResult]:
        """Return up to ``k`` approximate nearest neighbours, nearest first."""
        if k <= 0:
            raise ValueError("k must be positive")
        q = self._validate(query)
        if not self._nodes or self._entry_point is None:
            return []
        ef = max(ef_search if ef_search is not None else self.ef_search, k)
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
            for dist, nid in candidates[:k]
        ]
        return results

    # -- internals ----------------------------------------------------
    def _validate(self, vector: Sequence[float]) -> tuple[float, ...]:
        vec = tuple(float(x) for x in vector)
        if len(vec) != self.dim:
            raise ValueError(
                f"dimension mismatch: expected {self.dim}, got {len(vec)}"
            )
        return vec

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
        return len(self._nodes)

    def __contains__(self, id: Hashable) -> bool:
        return id in self._nodes

    @property
    def max_level(self) -> int:
        return self._max_level

    def get(self, id: Hashable) -> tuple[float, ...] | None:
        node = self._nodes.get(id)
        return node.vector if node else None
