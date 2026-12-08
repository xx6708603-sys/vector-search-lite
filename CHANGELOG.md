# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.1.0] - 2026-12-08

### Added

- `BruteForceIndex`: exact k-nearest-neighbour search over all stored vectors.
- `HNSWIndex`: multi-layer HNSW approximate index with `M`, `ef_construction`
  and `ef_search` parameters and incremental insertion.
- Distance metrics: cosine (`"cosine"`), inner product (`"ip"`), and L2 (`"l2"`).
- Vectors keyed by arbitrary hashable ids with optional metadata dicts.
- `recall_at_k` and `evaluate_recall` helpers to measure approximate recall
  against exact results.
- `examples/demo.py` showing exact search, HNSW search, and recall evaluation.
- Unit test suite covering exact-search correctness, HNSW recall, empty
  indexes, dimension errors, oversized `k`, and incremental insertion.
