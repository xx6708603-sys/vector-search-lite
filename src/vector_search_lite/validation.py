"""Shared input validation for every index type.

All indexes in this package share the same edge-case policy, enforced
here so behaviour cannot drift between index implementations:

- Vectors and queries must have exactly ``dim`` components.
- Every component must be a finite number. NaN and +/-inf are
  rejected with ``ValueError`` because they silently corrupt ordering
  (NaN comparisons are always false) and distance arithmetic.
- Non-numeric components raise ``ValueError`` with the offending
  position named, instead of leaking a bare ``TypeError``/``ValueError``
  from ``float()``.
- ``k`` must be a positive integer. ``k`` larger than the live index
  size is *not* an error: search simply returns everything available.
- Duplicate ids follow an upsert policy in ``add`` (the new vector and
  metadata replace the old ones); ``update`` is stricter and raises
  ``KeyError`` for an id that is not currently live.
"""

from __future__ import annotations

import math
from typing import Any, Sequence


def validate_dim(dim: int) -> int:
    """Return ``dim`` if it is a positive int, else raise ``ValueError``."""
    if isinstance(dim, bool) or not isinstance(dim, int):
        raise ValueError(f"dim must be a positive int, got {dim!r}")
    if dim <= 0:
        raise ValueError("dim must be positive")
    return dim


def validate_k(k: int) -> int:
    """Return ``k`` if it is a positive int, else raise ``ValueError``."""
    if isinstance(k, bool) or not isinstance(k, int):
        raise ValueError(f"k must be a positive int, got {k!r}")
    if k <= 0:
        raise ValueError("k must be positive")
    return k


def validate_vector(vector: Sequence[float], dim: int, *, what: str = "vector") -> tuple[float, ...]:
    """Coerce ``vector`` to a tuple of finite floats of length ``dim``.

    Raises ``ValueError`` on dimension mismatch, non-numeric components,
    or NaN/inf components. The ``what`` label ("vector" or "query") is
    included in messages so callers can tell which input was rejected.
    """
    try:
        items = list(vector)
    except TypeError:
        raise ValueError(f"{what} must be a sequence of numbers, got {type(vector).__name__}") from None
    if len(items) != dim:
        raise ValueError(f"dimension mismatch: expected {dim}, got {len(items)}")
    out: list[float] = []
    for pos, value in enumerate(items):
        try:
            number = float(value)
        except (TypeError, ValueError):
            raise ValueError(f"{what}[{pos}] is not a number: {value!r}") from None
        if math.isnan(number):
            raise ValueError(f"{what}[{pos}] is NaN; NaN vectors are not supported")
        if math.isinf(number):
            raise ValueError(f"{what}[{pos}] is infinite; inf vectors are not supported")
        out.append(number)
    return tuple(out)


def validate_finite_pair(a: Sequence[float], b: Sequence[float]) -> None:
    """Reject NaN/inf components in a pair of vectors (used by distances)."""
    for label, vec in (("a", a), ("b", b)):
        for pos, value in enumerate(vec):
            number = float(value)
            if math.isnan(number):
                raise ValueError(f"{label}[{pos}] is NaN; NaN vectors are not supported")
            if math.isinf(number):
                raise ValueError(f"{label}[{pos}] is infinite; inf vectors are not supported")


def validate_metadata(metadata: dict[str, Any] | None) -> dict[str, Any]:
    """Return a defensive copy of ``metadata`` (``{}`` when ``None``)."""
    if metadata is None:
        return {}
    if not isinstance(metadata, dict):
        raise ValueError(f"metadata must be a dict or None, got {type(metadata).__name__}")
    return dict(metadata)


def normalize(vector: Sequence[float]) -> tuple[float, ...]:
    """Return the L2-normalized vector; the zero vector maps to itself."""
    norm = math.sqrt(sum(float(x) * float(x) for x in vector))
    if norm == 0.0:
        return tuple(float(x) for x in vector)
    return tuple(float(x) / norm for x in vector)


def mean_vector(vectors: Sequence[Sequence[float]], dim: int) -> tuple[float, ...]:
    """Component-wise mean of ``vectors`` (must be non-empty)."""
    if not vectors:
        raise ValueError("cannot average an empty set of vectors")
    totals = [0.0] * dim
    for vec in vectors:
        for i, value in enumerate(vec):
            totals[i] += float(value)
    n = float(len(vectors))
    return tuple(t / n for t in totals)
