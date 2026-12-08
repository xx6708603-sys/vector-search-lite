"""Recall evaluation: compare an approximate index against exact results."""

from __future__ import annotations

from typing import Sequence

from .types import SearchResult


def recall_at_k(
    approx: Sequence[SearchResult],
    exact: Sequence[SearchResult],
    k: int | None = None,
) -> float:
    """Fraction of exact top-k ids also found in the approximate top-k.

    If ``k`` is omitted, the length of ``exact`` is used.
    Returns 1.0 when the exact result set is empty.
    """
    if k is None:
        k = len(exact)
    if k <= 0:
        raise ValueError("k must be positive")
    exact_ids = {r.id for r in exact[:k]}
    if not exact_ids:
        return 1.0
    approx_ids = {r.id for r in approx[:k]}
    return len(exact_ids & approx_ids) / len(exact_ids)


def evaluate_recall(approx_index, exact_index, queries, k: int = 10) -> float:
    """Mean recall@k of ``approx_index`` vs ``exact_index`` over ``queries``.

    Both indexes must expose ``search(query, k=...)``.
    """
    queries = list(queries)
    if not queries:
        raise ValueError("queries must not be empty")
    total = 0.0
    for q in queries:
        exact = exact_index.search(q, k=k)
        approx = approx_index.search(q, k=k)
        total += recall_at_k(approx, exact, k=k)
    return total / len(queries)
