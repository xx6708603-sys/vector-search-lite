"""Scalar int8 quantization: 4x smaller vectors, bounded error.

``ScalarQuantizer`` maps each dimension independently onto 256 levels
between a per-dimension minimum and maximum (fitted from data, or a
fixed symmetric range). Encoding stores one byte per component;
decoding reconstructs an approximation whose per-component error is
at most half a quantization step: ``(max - min) / 510``.

``QuantizedIndex`` stores only the int8 codes and searches by
dequantizing on the fly (asymmetric distance: the query stays in
float, stored vectors are reconstructed). That keeps the API
identical to the other indexes while cutting vector storage from 8
bytes to 1 byte per component. Error is measurable, not hand-waved:
``error_report`` and ``distance_error`` quantify reconstruction and
distance distortion against the exact float vectors.
"""

from __future__ import annotations

from typing import Any, Hashable, Iterable, Sequence

from .distances import distance, validate_metric
from .filters import FilterSpec, matches_filter, validate_filter
from .stats import INT8_BYTES, IndexStats, estimate_memory, metadata_bytes
from .types import SearchResult
from .validation import validate_dim, validate_k, validate_metadata, validate_vector

LEVELS = 256


class ScalarQuantizer:
    """Per-dimension affine int8 quantizer.

    Parameters
    ----------
    dim:
        Vector dimensionality.
    value_range:
        Optional ``(lo, hi)`` applied to every dimension, making the
        quantizer usable immediately. Without it, call ``fit`` on
        representative vectors first (per-dimension ranges are then
        tighter and error smaller).
    """

    def __init__(self, dim: int, value_range: tuple[float, float] | None = None) -> None:
        self.dim = validate_dim(dim)
        self._mins: tuple[float, ...] | None = None
        self._maxs: tuple[float, ...] | None = None
        if value_range is not None:
            lo, hi = value_range
            lo, hi = float(lo), float(hi)
            if not lo < hi:
                raise ValueError(f"value_range must satisfy lo < hi, got {value_range!r}")
            self._mins = tuple(lo for _ in range(dim))
            self._maxs = tuple(hi for _ in range(dim))

    @property
    def fitted(self) -> bool:
        return self._mins is not None

    @property
    def mins(self) -> tuple[float, ...]:
        self._require_fitted()
        assert self._mins is not None
        return self._mins

    @property
    def maxs(self) -> tuple[float, ...]:
        self._require_fitted()
        assert self._maxs is not None
        return self._maxs

    def fit(self, vectors: Iterable[Sequence[float]]) -> "ScalarQuantizer":
        """Set per-dimension ranges from ``vectors``. Returns self."""
        rows = [validate_vector(v, self.dim) for v in vectors]
        if not rows:
            raise ValueError("cannot fit quantizer on zero vectors")
        mins = []
        maxs = []
        for i in range(self.dim):
            column = [row[i] for row in rows]
            lo, hi = min(column), max(column)
            if hi == lo:
                # Degenerate dimension: widen by 1 so the step is finite;
                # every value still encodes to the middle of the range.
                hi = lo + 1.0
            mins.append(lo)
            maxs.append(hi)
        self._mins = tuple(mins)
        self._maxs = tuple(maxs)
        return self

    def step(self, dim_index: int) -> float:
        """Quantization step (level width) for one dimension."""
        self._require_fitted()
        assert self._mins is not None and self._maxs is not None
        return (self._maxs[dim_index] - self._mins[dim_index]) / (LEVELS - 1)

    def max_component_error(self, dim_index: int) -> float:
        """Worst-case absolute reconstruction error for one dimension."""
        return self.step(dim_index) / 2.0

    def encode(self, vector: Sequence[float]) -> tuple[int, ...]:
        """Encode a vector to int8 codes in ``[0, 255]`` (clamped)."""
        self._require_fitted()
        vec = validate_vector(vector, self.dim)
        assert self._mins is not None and self._maxs is not None
        codes = []
        for i, value in enumerate(vec):
            lo, hi = self._mins[i], self._maxs[i]
            scaled = (value - lo) / (hi - lo) * (LEVELS - 1)
            code = int(round(scaled))
            codes.append(max(0, min(LEVELS - 1, code)))
        return tuple(codes)

    def decode(self, code: Sequence[int]) -> tuple[float, ...]:
        """Reconstruct an approximate float vector from int8 codes."""
        self._require_fitted()
        if len(code) != self.dim:
            raise ValueError(f"dimension mismatch: expected {self.dim}, got {len(code)}")
        assert self._mins is not None and self._maxs is not None
        out = []
        for i, value in enumerate(code):
            if not isinstance(value, int) or isinstance(value, bool) or not 0 <= value < LEVELS:
                raise ValueError(f"code[{i}] must be an int in [0, {LEVELS - 1}], got {value!r}")
            lo, hi = self._mins[i], self._maxs[i]
            out.append(lo + (value / (LEVELS - 1)) * (hi - lo))
        return tuple(out)

    def component_errors(self, vector: Sequence[float]) -> tuple[float, ...]:
        """Absolute per-component reconstruction error for one vector."""
        vec = validate_vector(vector, self.dim)
        decoded = self.decode(self.encode(vec))
        return tuple(abs(a - b) for a, b in zip(vec, decoded))

    def _require_fitted(self) -> None:
        if self._mins is None or self._maxs is None:
            raise RuntimeError(
                "quantizer is not fitted; call fit(vectors) or pass value_range"
            )

    def to_dict(self) -> dict[str, Any]:
        """JSON-serializable quantizer parameters (for persistence)."""
        self._require_fitted()
        return {"dim": self.dim, "mins": list(self.mins), "maxs": list(self.maxs)}

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ScalarQuantizer":
        """Rebuild a quantizer from ``to_dict`` output."""
        quantizer = cls(dim=int(data["dim"]))
        mins = tuple(float(x) for x in data["mins"])
        maxs = tuple(float(x) for x in data["maxs"])
        if len(mins) != quantizer.dim or len(maxs) != quantizer.dim:
            raise ValueError("quantizer mins/maxs length does not match dim")
        for lo, hi in zip(mins, maxs):
            if not lo < hi:
                raise ValueError("quantizer range must satisfy min < max per dimension")
        quantizer._mins = mins
        quantizer._maxs = maxs
        return quantizer


def measure_quantization_error(
    quantizer: ScalarQuantizer, vectors: Iterable[Sequence[float]]
) -> dict[str, float]:
    """Mean/max absolute component error of ``quantizer`` over ``vectors``."""
    rows = [validate_vector(v, quantizer.dim) for v in vectors]
    if not rows:
        raise ValueError("cannot measure quantization error on zero vectors")
    total = 0.0
    worst = 0.0
    count = 0
    for row in rows:
        for err in quantizer.component_errors(row):
            total += err
            worst = max(worst, err)
            count += 1
    return {
        "mean_abs_error": total / count,
        "max_abs_error": worst,
        "vectors": float(len(rows)),
        "components": float(count),
    }


class QuantizedIndex:
    """Exact scan over int8-quantized vectors (dequantize-on-search).

    The query is *not* quantized (asymmetric distance), which keeps
    distance error roughly half of symmetric quantization. Fit the
    quantizer with ``fit`` (or pass ``value_range``) before adding;
    ``add_many`` auto-fits from its items when the quantizer is not
    fitted yet, as a convenience for one-shot builds.

    Duplicate-id policy: ``add`` is an upsert; ``update`` raises
    ``KeyError`` for a missing id. ``delete`` tombstones; ``compact``
    drops tombstoned codes.
    """

    index_type = "quantized"

    def __init__(
        self,
        dim: int,
        metric: str = "cosine",
        value_range: tuple[float, float] | None = None,
    ) -> None:
        self.dim = validate_dim(dim)
        self.metric = validate_metric(metric)
        self.quantizer = ScalarQuantizer(dim=dim, value_range=value_range)
        self._codes: dict[Hashable, tuple[int, ...]] = {}
        self._metadata: dict[Hashable, dict[str, Any]] = {}
        self._tombstones: set[Hashable] = set()

    def fit(self, vectors: Iterable[Sequence[float]]) -> "QuantizedIndex":
        """Fit the quantizer on representative vectors. Returns self."""
        self.quantizer.fit(vectors)
        return self

    @property
    def fitted(self) -> bool:
        return self.quantizer.fitted

    # -- mutation -------------------------------------------------------
    def add(
        self,
        id: Hashable,
        vector: Sequence[float],
        metadata: dict[str, Any] | None = None,
    ) -> None:
        """Quantize and store one vector (upsert). Requires a fitted quantizer."""
        if not self.quantizer.fitted:
            raise RuntimeError(
                "QuantizedIndex is not fitted; call fit(vectors), pass "
                "value_range, or use add_many which auto-fits"
            )
        vec = validate_vector(vector, self.dim)
        self._codes[id] = self.quantizer.encode(vec)
        self._metadata[id] = validate_metadata(metadata)
        self._tombstones.discard(id)

    def add_many(
        self,
        items: Iterable[tuple[Hashable, Sequence[float]]]
        | Iterable[tuple[Hashable, Sequence[float], dict[str, Any] | None]],
    ) -> int:
        """Add many items; auto-fits the quantizer from them if needed.

        Returns how many items were processed. Auto-fit uses exactly
        the vectors in this batch, so ranges cover them by construction.
        """
        materialized = list(items)
        parsed: list[tuple[Hashable, tuple[float, ...], dict[str, Any] | None]] = []
        for item in materialized:
            if len(item) == 2:  # type: ignore[arg-type]
                id_, vec = item  # type: ignore[misc]
                parsed.append((id_, validate_vector(vec, self.dim), None))
            elif len(item) == 3:  # type: ignore[arg-type]
                id_, vec, meta = item  # type: ignore[misc]
                parsed.append((id_, validate_vector(vec, self.dim), meta))
            else:
                raise ValueError(f"add_many items must have 2 or 3 elements, got {len(item)}")  # type: ignore[arg-type]
        if parsed and not self.quantizer.fitted:
            self.quantizer.fit([vec for _, vec, _ in parsed])
        for id_, vec, meta in parsed:
            self.add(id_, vec, meta)
        return len(parsed)

    def update(
        self,
        id: Hashable,
        vector: Sequence[float],
        metadata: dict[str, Any] | None = None,
    ) -> None:
        """Replace a live id's vector. Raises KeyError if missing."""
        if id not in self._codes or id in self._tombstones:
            raise KeyError(f"cannot update missing id: {id!r}")
        kept = dict(self._metadata.get(id, {})) if metadata is None else metadata
        self.add(id, vector, kept)

    def delete(self, id: Hashable) -> bool:
        """Tombstone-delete one id; returns True if a live entry was deleted."""
        if id in self._codes and id not in self._tombstones:
            self._tombstones.add(id)
            return True
        return False

    def remove(self, id: Hashable) -> bool:
        """Physically remove one id; returns True if it existed."""
        if id not in self._codes:
            return False
        del self._codes[id]
        self._metadata.pop(id, None)
        self._tombstones.discard(id)
        return True

    def compact(self) -> int:
        """Drop tombstoned codes; returns how many were dropped."""
        dropped = 0
        for id in list(self._tombstones):
            if self._codes.pop(id, None) is not None:
                dropped += 1
            self._metadata.pop(id, None)
        self._tombstones.clear()
        return dropped

    # -- query ------------------------------------------------------------
    def search(
        self,
        query: Sequence[float],
        k: int = 10,
        filter: FilterSpec = None,
    ) -> list[SearchResult]:
        """Return the ``k`` closest dequantized vectors, nearest first.

        Distances are computed against reconstructed (dequantized)
        vectors, so they differ from exact float distances by the
        quantization error; ``distance_error`` measures that gap.
        """
        validate_k(k)
        validate_filter(filter)
        q = validate_vector(query, self.dim, what="query")
        if len(self) == 0:
            return []
        scored = [
            SearchResult(
                id=vid,
                distance=distance(q, self.quantizer.decode(code), self.metric),
                metadata=dict(self._metadata.get(vid, {})),
            )
            for vid, code in self._codes.items()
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

    # -- error measurement --------------------------------------------------
    def error_report(self, vectors: Iterable[Sequence[float]]) -> dict[str, float]:
        """Reconstruction error of this index's quantizer over ``vectors``."""
        return measure_quantization_error(self.quantizer, vectors)

    def distance_error(self, query: Sequence[float], vector: Sequence[float]) -> float:
        """|exact distance - quantized distance| for one query/vector pair."""
        q = validate_vector(query, self.dim, what="query")
        vec = validate_vector(vector, self.dim)
        exact = distance(q, vec, self.metric)
        approx = distance(q, self.quantizer.decode(self.quantizer.encode(vec)), self.metric)
        return abs(exact - approx)

    def code_of(self, id: Hashable) -> tuple[int, ...] | None:
        """Stored int8 code of a live id, or ``None``."""
        if id in self._tombstones:
            return None
        return self._codes.get(id)

    # -- introspection --------------------------------------------------------
    def stats(self) -> IndexStats:
        """Size, tombstones and memory estimate at 1 byte per component."""
        meta_total = sum(metadata_bytes(m) for m in self._metadata.values())
        return IndexStats(
            index_type=self.index_type,
            size=len(self),
            tombstones=len(self._tombstones),
            dim=self.dim,
            metric=self.metric,
            memory_estimate_bytes=estimate_memory(
                stored_entries=len(self._codes),
                dim=self.dim,
                bytes_per_component=INT8_BYTES,
                metadata_total_bytes=meta_total,
            ),
            extra={
                "stored_entries": len(self._codes),
                "fitted": self.fitted,
                "bytes_per_component": INT8_BYTES,
                "float64_equivalent_bytes": estimate_memory(
                    stored_entries=len(self._codes), dim=self.dim,
                    metadata_total_bytes=meta_total,
                ),
            },
        )

    def ids(self) -> list[Hashable]:
        """Live ids in insertion order."""
        return [vid for vid in self._codes if vid not in self._tombstones]

    def get_metadata(self, id: Hashable) -> dict[str, Any] | None:
        """Metadata of a live id, or ``None`` if missing/tombstoned."""
        if id in self._codes and id not in self._tombstones:
            return dict(self._metadata.get(id, {}))
        return None

    def entries(self) -> list[tuple[Hashable, tuple[float, ...], dict[str, Any]]]:
        """Live ``(id, dequantized vector, metadata)`` triples in insertion order."""
        return [
            (vid, self.quantizer.decode(code), dict(self._metadata.get(vid, {})))
            for vid, code in self._codes.items()
            if vid not in self._tombstones
        ]

    def code_entries(self) -> list[tuple[Hashable, tuple[int, ...], dict[str, Any]]]:
        """Live ``(id, code, metadata)`` triples (persistence path)."""
        return [
            (vid, code, dict(self._metadata.get(vid, {})))
            for vid, code in self._codes.items()
            if vid not in self._tombstones
        ]

    # -- persistence ------------------------------------------------------------
    def save(self, path: str) -> None:
        """Save codes + quantizer parameters + config to JSON."""
        from .persistence import save_index

        save_index(self, path)

    @classmethod
    def load(cls, path: str) -> "QuantizedIndex":
        """Load an index saved by ``save``; the file must hold this type."""
        from .persistence import load_index

        index = load_index(path)
        if not isinstance(index, cls):
            raise ValueError(f"file holds a {index.index_type} index, not {cls.index_type}")
        return index

    def _restore_code(self, id: Hashable, code: Sequence[int], metadata: dict[str, Any]) -> None:
        """Restore one saved code verbatim (load path; no re-quantization)."""
        decoded = self.quantizer.decode(code)  # validates code range/dim
        del decoded
        self._codes[id] = tuple(int(c) for c in code)
        self._metadata[id] = validate_metadata(metadata)
        self._tombstones.discard(id)

    # -- helpers ------------------------------------------------------------------
    def __len__(self) -> int:
        return len(self._codes) - len(self._tombstones)

    def __contains__(self, id: Hashable) -> bool:
        return id in self._codes and id not in self._tombstones

    def get(self, id: Hashable) -> tuple[float, ...] | None:
        """Dequantized vector of a live id, or ``None``."""
        if id in self._tombstones:
            return None
        code = self._codes.get(id)
        return self.quantizer.decode(code) if code is not None else None
