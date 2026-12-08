"""vector-search-lite: a tiny, dependency-free vector search library.

Provides an exact brute-force index and an HNSW approximate index,
with cosine / inner-product / L2 metrics and a recall@k evaluator.
"""

from .brute_force import BruteForceIndex
from .distances import (
    SUPPORTED_METRICS,
    cosine_distance,
    distance,
    inner_product_distance,
    l2_distance,
)
from .hnsw import HNSWIndex
from .recall import evaluate_recall, recall_at_k
from .types import SearchResult

__version__ = "0.1.0"

__all__ = [
    "BruteForceIndex",
    "HNSWIndex",
    "SearchResult",
    "SUPPORTED_METRICS",
    "cosine_distance",
    "distance",
    "evaluate_recall",
    "inner_product_distance",
    "l2_distance",
    "recall_at_k",
    "__version__",
]
