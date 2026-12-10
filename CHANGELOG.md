# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [2.0.0] - 2026-12-10

### Added

- `IVFIndex`: k-means trained inverted lists (`nlist`/`nprobe`, seeded
  deterministic training, spherical k-means for cosine, empty-cluster
  repair); `nprobe == nlist` degenerates to exact search.
- `ScalarQuantizer` + `QuantizedIndex`: per-dimension int8 scalar
  quantization with dequantize-on-search (asymmetric distance) and
  measurable reconstruction/distance error (`error_report`,
  `distance_error`, `measure_quantization_error`).
- JSON persistence (`save_index`/`load_index`, per-index
  `save`/`load`): vectors/codes + metadata + config with exact float
  round-trip; HNSW rebuilds deterministically from the saved seed,
  IVF restores centroids, quantized indexes restore codes verbatim.
- Metadata-filtered search on every index (`filter=`): equality,
  inclusive ranges, membership, operator dicts (`gt`/`gte`/`lt`/`lte`/
  `ne`/`in`/`not_in`/`exists`), callables, and AND-combined specs.
- Tombstone deletes with `compact()` on every index, plus strict
  `update()` (`KeyError` for missing ids; `add` remains an upsert).
- Batch APIs: `add_many` returns the processed count; `search_many`
  runs one search per query.
- `stats()` returning `IndexStats` (live size, tombstones, dim,
  metric, deterministic memory estimate, type-specific extras).
- `benchmarks/bench.py`, `llms.txt`, and `ci/tests.yml` (GitHub
  Actions, Python 3.11/3.12).
- Test suite expanded from 22 to 120+ tests, including seeded
  randomized comparisons of every approximate/filtered/persisted
  path against the exact reference.

### Changed

- Shared validation now rejects NaN/inf vector and query components
  and non-integer `k` with clear `ValueError`s on every index and in
  the distance functions.
- `len()`, `in`, and `get()` reflect live entries only (tombstones
  excluded) on every index.

### Compatibility

- The v0.1 public API (`BruteForceIndex`, `HNSWIndex`, `SearchResult`,
  distance functions, recall helpers) is unchanged in behaviour; all
  22 original tests pass unmodified. `remove()` keeps its original
  physical-delete semantics; `delete()` is the new tombstone path.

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
