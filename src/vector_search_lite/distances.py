"""Distance functions. All return a value where smaller means closer."""

from __future__ import annotations

import math
from typing import Sequence

Vector = Sequence[float]

SUPPORTED_METRICS = ("cosine", "ip", "l2")


def _check_same_dim(a: Vector, b: Vector) -> None:
    if len(a) != len(b):
        raise ValueError(f"dimension mismatch: {len(a)} vs {len(b)}")


def _reject_non_finite(value: float) -> float:
    # NaN/inf components always poison the accumulated sums below, so
    # checking the scalar accumulators rejects them without a second
    # pass over the vectors (indexes additionally validate components
    # at the add/search boundary with position-specific messages).
    if not math.isfinite(value):
        raise ValueError("NaN/inf vectors are not supported")
    return value


def cosine_distance(a: Vector, b: Vector) -> float:
    """1 - cosine similarity, in [0, 2]. Zero vectors have distance 1.0."""
    _check_same_dim(a, b)
    dot = _reject_non_finite(sum(x * y for x, y in zip(a, b)))
    norm_a = _reject_non_finite(math.sqrt(sum(x * x for x in a)))
    norm_b = _reject_non_finite(math.sqrt(sum(y * y for y in b)))
    if norm_a == 0.0 or norm_b == 0.0:
        return 1.0
    similarity = dot / (norm_a * norm_b)
    # Clamp for floating-point safety.
    similarity = max(-1.0, min(1.0, similarity))
    return 1.0 - similarity


def inner_product_distance(a: Vector, b: Vector) -> float:
    """Negative inner product, so larger dot products are 'closer'."""
    _check_same_dim(a, b)
    return -_reject_non_finite(sum(x * y for x, y in zip(a, b)))


def l2_distance(a: Vector, b: Vector) -> float:
    """Euclidean (L2) distance."""
    _check_same_dim(a, b)
    return _reject_non_finite(math.sqrt(sum((x - y) ** 2 for x, y in zip(a, b))))


def distance(a: Vector, b: Vector, metric: str = "cosine") -> float:
    """Dispatch to a distance function by metric name.

    Metrics: ``"cosine"``, ``"ip"`` (inner product), ``"l2"``.
    """
    if metric == "cosine":
        return cosine_distance(a, b)
    if metric == "ip":
        return inner_product_distance(a, b)
    if metric == "l2":
        return l2_distance(a, b)
    raise ValueError(
        f"unsupported metric {metric!r}; expected one of {SUPPORTED_METRICS}"
    )


def validate_metric(metric: str) -> str:
    if metric not in SUPPORTED_METRICS:
        raise ValueError(
            f"unsupported metric {metric!r}; expected one of {SUPPORTED_METRICS}"
        )
    return metric
