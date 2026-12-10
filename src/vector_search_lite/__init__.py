"""vector-search-lite: a tiny, dependency-free vector search library.

Four indexes behind one API — exact brute force, HNSW, IVF (k-means
inverted lists) and int8-quantized exact scan — with cosine /
inner-product / L2 metrics, metadata-filtered search, tombstone
deletes with compaction, JSON persistence, batch APIs, index stats,
and a recall@k evaluator that measures approximate results against
exact ones. Standard library only; no third-party packages.
"""

from .brute_force import BruteForceIndex
from .distances import (
    SUPPORTED_METRICS,
    cosine_distance,
    distance,
    inner_product_distance,
    l2_distance,
)
from .filters import describe_filter, matches_filter, validate_filter
from .hnsw import HNSWIndex
from .ivf import IVFIndex
from .persistence import index_from_dict, index_to_dict, load_index, save_index
from .quantization import QuantizedIndex, ScalarQuantizer, measure_quantization_error
from .recall import evaluate_recall, recall_at_k
from .stats import IndexStats
from .types import SearchResult

__version__ = "2.0.0"

__all__ = [
    "BruteForceIndex",
    "HNSWIndex",
    "IVFIndex",
    "IndexStats",
    "QuantizedIndex",
    "ScalarQuantizer",
    "SearchResult",
    "SUPPORTED_METRICS",
    "cosine_distance",
    "describe_filter",
    "distance",
    "evaluate_recall",
    "index_from_dict",
    "index_to_dict",
    "inner_product_distance",
    "l2_distance",
    "load_index",
    "matches_filter",
    "measure_quantization_error",
    "recall_at_k",
    "save_index",
    "validate_filter",
    "__version__",
]
