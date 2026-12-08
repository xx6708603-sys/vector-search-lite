"""Shared types."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Hashable


@dataclass(frozen=True)
class SearchResult:
    """A single search hit.

    ``distance`` follows the index metric: smaller is closer.
    For cosine it is ``1 - similarity``; for inner product it is
    ``-dot``; for L2 it is Euclidean distance.
    """

    id: Hashable
    distance: float
    metadata: dict[str, Any] = field(default_factory=dict)

    def __repr__(self) -> str:  # keep output short and stable for demos
        return f"SearchResult(id={self.id!r}, distance={self.distance:.6f}, metadata={self.metadata!r})"
