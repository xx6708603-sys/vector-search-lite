# vector-search-lite

A tiny, dependency-free vector search library for Python 3.11+. It provides
exact brute-force k-nearest-neighbour search and an HNSW approximate index,
plus a recall@k self-check that measures how close the approximate results
are to the exact ones.

No third-party packages are required — the implementation uses only the
Python standard library.

## Features

- **Exact search** — `BruteForceIndex` scans every vector and returns the
  true nearest neighbours.
- **HNSW approximate search** — `HNSWIndex` builds a multi-layer proximity
  graph (Malkov & Yashunin, 2016) with configurable `M`, `ef_construction`,
  and `ef_search`, and supports incremental insertion without rebuilding.
- **Three metrics** — cosine (`"cosine"`), inner product (`"ip"`), and
  Euclidean / L2 (`"l2"`). Distances always follow "smaller is closer":
  cosine distance is `1 - similarity`, inner-product distance is `-dot`.
- **Ids and metadata** — vectors are stored under any hashable id, with an
  optional metadata dict returned alongside each hit.
- **Recall self-check** — `recall_at_k` and `evaluate_recall` compare an
  approximate index against exact results.

## Installation

```bash
pip install .
```

Or use it straight from a checkout without installing:

```bash
PYTHONPATH=src python examples/demo.py
```

## Quick start

```python
from vector_search_lite import BruteForceIndex, HNSWIndex, evaluate_recall

# Exact search
exact = BruteForceIndex(dim=3, metric="cosine")
exact.add("apple", [1.0, 0.0, 0.0], {"kind": "fruit"})
exact.add("banana", [0.9, 0.1, 0.0], {"kind": "fruit"})
exact.add("car", [0.0, 0.0, 1.0], {"kind": "vehicle"})

for hit in exact.search([1.0, 0.0, 0.0], k=2):
    print(hit.id, hit.distance, hit.metadata)

# HNSW approximate search (same add/search API)
hnsw = HNSWIndex(dim=3, metric="cosine", M=16, ef_construction=200, ef_search=50)
hnsw.add("apple", [1.0, 0.0, 0.0])
hnsw.add("banana", [0.9, 0.1, 0.0])
hnsw.add("car", [0.0, 0.0, 1.0])

for hit in hnsw.search([1.0, 0.0, 0.0], k=2):
    print(hit.id, hit.distance)

# Measure approximate quality against exact results
recall = evaluate_recall(hnsw, exact, queries=[[1.0, 0.0, 0.0]], k=2)
print(f"recall@2: {recall:.4f}")
```

## Example output

Real output of `PYTHONPATH=src python examples/demo.py`
(Python 3.12.3, 300 random 16-dimensional vectors, seed 7):

```text
Exact search for [1, 0, 0] (k=2):
  apple: distance=0.000000 metadata={'kind': 'fruit'}
  banana: distance=0.006116 metadata={'kind': 'fruit'}

HNSW search for query 0 (k=5):
  v98: distance=0.277827
  v111: distance=0.411664
  v193: distance=0.412589
  v166: distance=0.419851
  v208: distance=0.425864

Exact search for query 0 (k=5):
  v98: distance=0.277827
  v111: distance=0.411664
  v193: distance=0.412589
  v166: distance=0.419851
  v208: distance=0.425864

HNSW recall@10 over 20 queries: 1.0000
```

On this small random dataset the HNSW top-5 matches the exact top-5 and
recall@10 is 1.0000. Larger or harder datasets will show the usual
speed/recall trade-off, which you can tune with `ef_search` (higher =
slower, more accurate) and `M` / `ef_construction` (higher = better graph,
more memory and build time).

## API overview

### `BruteForceIndex(dim, metric="cosine")`

- `add(id, vector, metadata=None)` — add or replace one vector.
- `add_many(items)` — add `(id, vector)` or `(id, vector, metadata)` tuples.
- `search(query, k=10)` — return up to `k` `SearchResult`s, nearest first.
  `k` larger than the index size returns everything; an empty index
  returns `[]`.
- `remove(id)`, `len(index)`, `id in index`, `get(id)`.

### `HNSWIndex(dim, metric="cosine", M=16, ef_construction=200, ef_search=50, seed=42)`

Same `add` / `add_many` / `search` surface as `BruteForceIndex`, plus:

- `search(query, k=10, ef_search=None)` — per-query `ef_search` override.
- `max_level` — highest graph layer currently built.
- Incremental insertion: vectors added after earlier searches are linked
  into the graph immediately and are searchable right away.

### Distances and recall

- `cosine_distance(a, b)`, `inner_product_distance(a, b)`,
  `l2_distance(a, b)`, and the dispatcher `distance(a, b, metric)`.
- `recall_at_k(approx, exact, k=None)` — fraction of exact top-k ids found
  in the approximate top-k.
- `evaluate_recall(approx_index, exact_index, queries, k=10)` — mean
  recall@k over a set of queries.

All indexes validate dimensionality: adding or querying with a vector whose
length differs from `dim` raises `ValueError`.

## Tuning HNSW

| Parameter | Effect of increasing it |
| --- | --- |
| `M` | Denser graph, higher recall, more memory. Layer 0 allows `2*M` neighbours. |
| `ef_construction` | Better graph quality, slower inserts. |
| `ef_search` | Higher recall per query, slower queries. Always at least `k`. |

A reasonable starting point is the default `M=16, ef_construction=200,
ef_search=50`; use `evaluate_recall` on your own data to pick values that
meet your recall target.

## Running the tests

```bash
python -m unittest discover -s tests -v
```

The suite (22 tests) covers hand-computed exact-search orderings for all
three metrics, HNSW recall@10 ≥ 0.8 on random data (cosine and L2), empty
indexes, dimension-mismatch errors, `k` larger than the index size,
incremental insertion, metadata round-tripping, and the recall helpers.

## Project layout

```text
src/vector_search_lite/
    __init__.py      public exports
    distances.py     cosine / inner-product / L2 distances
    brute_force.py   exact kNN index
    hnsw.py          HNSW approximate index
    recall.py        recall@k evaluation helpers
    types.py         SearchResult
tests/
    test_vector_search_lite.py
examples/
    demo.py
```

## License

MIT — see [LICENSE](LICENSE).
