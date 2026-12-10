"""Index statistics and deterministic memory estimates.

``IndexStats.memory_estimate_bytes`` is a documented estimate, not a
measurement of CPython object sizes: each stored vector costs
``dim * bytes_per_component`` bytes (8 for float64 storage, 1 for int8
codes) plus a fixed per-entry overhead for the id/metadata bookkeeping,
plus the JSON length of the metadata as a proxy for metadata size.
Graph/list structures add their own documented terms. The estimate is
deterministic for a given index state, which makes it testable.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any

PER_ENTRY_OVERHEAD_BYTES = 72
EDGE_BYTES = 8
FLOAT64_BYTES = 8
INT8_BYTES = 1


@dataclass(frozen=True)
class IndexStats:
    """Snapshot of an index's size and shape."""

    index_type: str
    size: int  # live (searchable) entries
    tombstones: int  # deleted-but-not-compacted entries
    dim: int
    metric: str
    memory_estimate_bytes: int
    extra: dict[str, Any] = field(default_factory=dict)

    def as_dict(self) -> dict[str, Any]:
        return {
            "index_type": self.index_type,
            "size": self.size,
            "tombstones": self.tombstones,
            "dim": self.dim,
            "metric": self.metric,
            "memory_estimate_bytes": self.memory_estimate_bytes,
            "extra": dict(self.extra),
        }


def metadata_bytes(metadata: dict[str, Any]) -> int:
    """Approximate metadata size as its compact JSON length."""
    if not metadata:
        return 0
    return len(json.dumps(metadata, default=str, separators=(",", ":")))


def estimate_memory(
    *,
    stored_entries: int,
    dim: int,
    bytes_per_component: int = FLOAT64_BYTES,
    metadata_total_bytes: int = 0,
    edges: int = 0,
    centroids: int = 0,
) -> int:
    """Deterministic memory estimate used by every index's ``stats()``."""
    vectors = stored_entries * dim * bytes_per_component
    overhead = stored_entries * PER_ENTRY_OVERHEAD_BYTES
    graph = edges * EDGE_BYTES
    centroid_bytes = centroids * dim * FLOAT64_BYTES
    return vectors + overhead + metadata_total_bytes + graph + centroid_bytes
