# vector-search-lite

**Vector search you can read in an afternoon: exact kNN, HNSW, IVF, and int8-quantized indexes in pure Python — zero dependencies, with the exact index built in as your recall oracle.**

Four indexes behind one API for Python 3.11+, standard library only. No native wheels to install, no server to run, no build step: copy the package or `pip install .` and search. Every approximate path can be measured against the built-in exact index with `evaluate_recall`, so you always know what the speed costs in accuracy.

Market context (GitHub topic heat, measured for this release): topic `vector-search` has 8,941 repos, head repo ruvnet/ruflo at 83,773 stars, heat score 85 (formula: 50 + 45 − 10 giant-head deduction); the `hnsw` subtopic has 817 repos. Demand is real and crowded at the heavyweight end — this library deliberately occupies the embeddable, dependency-free corner.

## Quickstart (3 steps)

**Step 1 — install** (or skip installing and use `PYTHONPATH=src` from a checkout):

```bash
pip install .
```

**Step 2 — build an index and search:**

```python
from vector_search_lite import BruteForceIndex, HNSWIndex, IVFIndex, QuantizedIndex

index = HNSWIndex(dim=3, metric="cosine")
index.add("apple", [1.0, 0.0, 0.0], {"kind": "fruit"})
index.add("banana", [0.9, 0.1, 0.0], {"kind": "fruit"})
index.add("car", [0.0, 0.0, 1.0], {"kind": "vehicle"})

for hit in index.search([1.0, 0.0, 0.0], k=2):
    print(hit.id, hit.distance, hit.metadata)
```

**Step 3 — verify quality, persist, ship:**

```python
from vector_search_lite import BruteForceIndex, evaluate_recall

exact = BruteForceIndex(dim=3, metric="cosine")
exact.add_many([("apple", [1.0, 0.0, 0.0]), ("banana", [0.9, 0.1, 0.0]), ("car", [0.0, 0.0, 1.0])])
print(evaluate_recall(index, exact, queries=[[1.0, 0.0, 0.0]], k=2))  # 1.0

index.save("index.json")          # JSON: vectors + metadata + config
restored = HNSWIndex.load("index.json")
```

## Features

| Index | Method | Exact? | Best for |
| --- | --- | --- | --- |
| `BruteForceIndex` | Full scan | Yes — the reference oracle | Small corpora, ground truth, tests |
| `HNSWIndex` | Multi-layer proximity graph (Malkov & Yashunin, 2016) | Approximate, tunable `ef_search` | Fast queries with high recall, incremental inserts |
| `IVFIndex` | Seeded k-means partitions + inverted lists (`nlist`/`nprobe`) | Approximate; `nprobe == nlist` is exact | Clustered data, controllable probe budget |
| `QuantizedIndex` | Per-dimension int8 scalar quantization, dequantize-on-search | Approximate with bounded, measurable error | 4x smaller vector storage (1 byte/component) |

Shared by every index:

- **Three metrics** — cosine (`"cosine"`, distance = `1 − similarity`), inner product (`"ip"`, distance = `−dot`), L2 (`"l2"`). Smaller is always closer.
- **Metadata-filtered search** — `search(..., filter={"kind": "fruit", "price": {"lte": 3}})`: equality, inclusive ranges, membership, `gt/gte/lt/lte/ne/in/not_in/exists` operators, callables, AND-combined specs.
- **Updates and deletes** — `add` is an upsert; `update` raises `KeyError` for missing ids; `delete` tombstones (excluded immediately), `compact()` reclaims storage and rebuilds to fresh-index equivalence; `remove` deletes physically.
- **Batch APIs** — `add_many` (returns count) and `search_many` (one result list per query).
- **JSON persistence** — `save`/`load` per index plus `save_index`/`load_index`; floats round-trip exactly, HNSW rebuilds deterministically from its seed, IVF restores centroids, quantized indexes restore codes verbatim.
- **Index stats** — `stats()` returns live size, tombstones, dim, metric, a deterministic memory estimate, and type-specific extras (HNSW edges/levels, IVF list sizes, int8 vs float64 bytes).
- **Recall self-check** — `recall_at_k` and `evaluate_recall` measure any approximate index against exact results.
- **Strict edge-case policy** — empty index returns `[]`; `k <= 0` raises; `k > size` returns everything; dim mismatches and NaN/inf components raise `ValueError` with clear messages.

## Benchmarks (measured, local machine)

Real output of `PYTHONPATH=src python3 benchmarks/bench.py` on the development machine (Python 3.12, synthetic Gaussian vectors, seed 1234, cosine, k=10, 50 queries per cell; latency is wall-clock mean/p95). Pure Python is not competing with native FAISS on raw speed — the point of this table is the recall/latency trade-off *within* the library, measured honestly:

| n | dim | index | build (s) | mean (ms) | p95 (ms) | recall@10 |
| ---: | ---: | --- | ---: | ---: | ---: | ---: |
| 200 | 8 | brute | 0.001 | 1.565 | 2.902 | 1.0000 |
| 200 | 8 | hnsw | 2.192 | 2.099 | 4.507 | 1.0000 |
| 200 | 8 | ivf p3/14 | 0.546 | 0.338 | 0.417 | 0.7920 |
| 200 | 8 | int8 | 0.004 | 6.393 | 25.587 | 0.9900 |
| 500 | 16 | brute | 0.002 | 6.577 | 13.694 | 1.0000 |
| 500 | 16 | hnsw | 10.382 | 4.384 | 5.860 | 1.0000 |
| 500 | 16 | ivf p5/22 | 2.513 | 1.536 | 1.824 | 0.7680 |
| 500 | 16 | int8 | 0.020 | 12.863 | 34.743 | 0.9940 |
| 1000 | 32 | brute | 0.008 | 29.136 | 82.700 | 1.0000 |
| 1000 | 32 | hnsw | 43.410 | 26.311 | 59.683 | 1.0000 |
| 1000 | 32 | ivf p7/31 | 36.393 | 7.705 | 47.688 | 0.6660 |
| 1000 | 32 | int8 | 0.343 | 85.415 | 195.427 | 0.9900 |

Quantization error at n=1000, dim=32: mean absolute component error 0.006241, max 0.014142; mean cosine distance error 0.001067, max 0.003735; memory estimate 104,000 bytes (int8) vs 328,000 bytes (float64 equivalent).

How to read this: HNSW holds recall@10 = 1.0000 at these sizes while beating brute-force latency from n=500 up. IVF is the fastest per query but Gaussian random data has no cluster structure, so its recall is the lowest here — on clustered data the same settings score ≥ 0.8 (see the test suite), and raising `nprobe` trades latency back for recall up to exact at `nprobe == nlist`. Int8 trades CPU (dequantize-on-search) for 3.2x smaller memory at 0.99 recall. Re-run `benchmarks/bench.py` on your machine and your data before choosing.

## Example output

Verbatim output of `PYTHONPATH=src python3 examples/demo.py` (deterministic, seed 7, 300 random 16-dimensional vectors):

```text
Exact search for [1, 0, 0] (k=2):
  apple: distance=0.000000 metadata={'kind': 'fruit', 'price': 3}
  banana: distance=0.006116 metadata={'kind': 'fruit', 'price': 2}

Filtered exact search, kind=fruit and price<=3 (k=2):
  apple: distance=0.000000 metadata={'kind': 'fruit', 'price': 3}
  banana: distance=0.006116 metadata={'kind': 'fruit', 'price': 2}

Exact search for query 0 (k=5):
  v98: distance=0.277827
  v111: distance=0.411664
  v193: distance=0.412589
  v166: distance=0.419851
  v208: distance=0.425864

HNSW search for query 0 (k=5):
  v98: distance=0.277827
  v111: distance=0.411664
  v193: distance=0.412589
  v166: distance=0.419851
  v208: distance=0.425864

IVF search for query 0 (k=5, nprobe=3 of 12):
  v98: distance=0.277827
  v111: distance=0.411664
  v193: distance=0.412589
  v208: distance=0.425864
  v105: distance=0.481820

Int8-quantized search for query 0 (k=5):
  v98: distance=0.279433
  v111: distance=0.409969
  v193: distance=0.413214
  v166: distance=0.419134
  v208: distance=0.425347

HNSW recall@10 over 20 queries: 1.0000
IVF recall@10 over 20 queries: 0.6850
Int8 recall@10 over 20 queries: 0.9850

Quantization mean_abs_error: 0.005508
Quantization max_abs_error: 0.012672

Deleted v98; new exact top-1: v111
compact() dropped 1 tombstone(s); live size: 299

IVF save/load round-trip identical top-5: True

HNSW stats: size=300 dim=16 edges=9874 max_level=2 memory_estimate_bytes=142592
Int8 stats: size=300 memory_estimate_bytes=30000 (float64 equivalent 63600)
```

## API overview

Every index supports: `add(id, vector, metadata=None)`, `add_many(items) -> int`, `update(id, vector, metadata=None)`, `delete(id) -> bool`, `remove(id) -> bool`, `compact() -> int`, `search(query, k=10, filter=None)`, `search_many(queries, k=10, filter=None)`, `stats()`, `ids()`, `entries()`, `get(id)`, `get_metadata(id)`, `save(path)`, `load(path)`, `len()`, `in`. Ids are any hashable (persistence supports `str`/`int`); metadata is a plain dict.

- **`BruteForceIndex(dim, metric="cosine")`** — exact scan; filtered search is exact by construction.
- **`HNSWIndex(dim, metric="cosine", M=16, ef_construction=200, ef_search=50, seed=42)`** — `search(..., ef_search=...)` per-query override; `max_level` property; filtered search falls back to an exact scan so filtered results always match the brute-force reference.
- **`IVFIndex(dim, metric="cosine", nlist=16, nprobe=4, seed=42, max_iter=50)`** — `train(vectors=None)` fits seeded k-means (k-means++ init, spherical for cosine, deterministic empty-cluster repair); `search(..., nprobe=...)` per-query override; `list_sizes()`, `centroids`, `trained`. Adding before training buffers entries; first search auto-trains.
- **`QuantizedIndex(dim, metric="cosine", value_range=None)`** — `fit(vectors)` sets per-dimension int8 ranges (`add_many` auto-fits); `error_report(vectors)`, `distance_error(query, vector)`, `code_of(id)`. Search uses asymmetric distance: the query stays float, stored vectors are dequantized.
- **`ScalarQuantizer(dim, value_range=None)`** — `fit/encode/decode/step/max_component_error/component_errors`; worst-case per-component error is `(max − min) / 510`.
- **Helpers** — `cosine_distance`, `inner_product_distance`, `l2_distance`, `distance(a, b, metric)`, `recall_at_k(approx, exact, k=None)`, `evaluate_recall(approx, exact, queries, k=10)`, `save_index`/`load_index`, `measure_quantization_error`, `validate_filter`/`matches_filter`, `IndexStats`.

### Filter semantics

A filter is `None` (match all), a callable `metadata -> bool`, a dict of key → condition, or a list of dicts (AND). Conditions: scalar = equality; `(lo, hi)` tuple = inclusive range; list/set = membership; operator dict with any of `eq, ne, gt, gte, lt, lte, in, not_in, exists`. A missing key fails every condition except `{"exists": False}`. Per index: brute-force and quantized filter during the scan (exact over stored/dequantized vectors); HNSW filtered search is exact via scan fallback; IVF filters within the probed lists, so it is exact when `nprobe == nlist`.

### Persistence format

JSON, format version 2: index type, dim, metric, type-specific config (HNSW `M`/ef/seed; IVF `nlist`/`nprobe`/seed/centroids; quantizer ranges), and live entries (`id`, `id_type`, `vector` or int8 `code`, `metadata`). Tombstones are not saved. Non-JSON-serializable metadata and non-`str`/`int` ids raise `TypeError` at save time rather than being silently mangled.

## Tuning

| Knob | Turn it up → | Cost |
| --- | --- | --- |
| HNSW `M` | Denser graph, higher recall | Memory, build time |
| HNSW `ef_construction` | Better graph quality | Slower inserts |
| HNSW `ef_search` | Higher recall per query | Slower queries |
| IVF `nlist` | Smaller lists, faster probes | More training cost; needs enough data |
| IVF `nprobe` | Higher recall (exact at `nprobe == nlist`) | Slower queries |
| Int8 range fit | Tighter per-dimension ranges → smaller error | Fit on representative data |

Defaults (`M=16, ef_construction=200, ef_search=50`; IVF `nlist≈√n, nprobe≈nlist/4`) are a reasonable start. Measure with `evaluate_recall` on your own data and pick values that meet your recall target.

## Why not a heavyweight vector database?

FAISS, Qdrant, Milvus, Weaviate, and pgvector are excellent — and each brings native binaries, a server process, or a database extension. vector-search-lite is for the cases where that weight is the problem:

- **Zero-dependency and embeddable** — pure stdlib Python; vendor it, run it offline, ship it in a CLI or a locked-down environment where wheels cannot be installed.
- **Exact对照 built in** — the brute-force oracle ships in the same package, so approximate quality is a measured number (`evaluate_recall`), not a hope. The test suite uses it to verify every approximate, filtered, quantized, and persisted path.
- **Readable end to end** — the whole core is ~2,400 lines with no generated code; you can audit, fork, or teach from it.
- **Honest limits** — pure Python will not beat native code at million-scale or high-QPS serving. If you outgrow ~10^5 vectors or need replication/access control, migrate to FAISS or a vector DB; the API (ids + metadata + filters) maps over cleanly.

## FAQ

**Which index should I start with?**
Start with `BruteForceIndex` while prototyping — it is exact and has no knobs. When queries feel slow, switch to `HNSWIndex` (same API), measure recall with `evaluate_recall`, and tune `ef_search`. Choose IVF when your data clusters naturally and you want a probe budget; choose int8 when memory matters more than CPU.

**How accurate is the approximate search, really?**
Measure it on your data: build a `BruteForceIndex` over the same vectors and call `evaluate_recall(approx, exact, queries, k=10)`. On this repo's benchmark data HNSW scored 1.0000, int8 0.990+, and IVF 0.67–0.79 on structureless Gaussian data (higher on clustered data, exact at full probe).

**Can I update or delete vectors after building?**
Yes. `add` upserts, `update` replaces a live id (and re-links/reassigns it in HNSW/IVF), `delete` tombstones so the vector vanishes from results immediately, and `compact()` reclaims storage — after compaction the index behaves exactly like a freshly built one over the live entries (this equivalence is tested).

**How do metadata filters work with approximate indexes?**
Filters use the same spec everywhere. Brute-force and quantized indexes apply them during their scan; HNSW falls back to an exact scan for filtered queries so results match the exact reference; IVF applies the filter inside the probed lists (exact when `nprobe == nlist`). If you need filtered *and* approximate-at-scale, IVF with a generous `nprobe` is the knob.

**What happens with NaN or infinite values in my embeddings?**
They are rejected with a `ValueError` naming the offending position, at add and at query time, on every index. Silently accepting NaN would corrupt result ordering, so the library refuses instead.

**Does it work with duplicate ids?**
`add` replaces the previous vector and metadata for that id (upsert). If you want strictness, use `update`, which raises `KeyError` when the id is not live.

**How big can I go before pure Python hurts?**
The benchmark above covers up to 1,000×32; the design target is up to roughly 10^5 vectors in-process. Beyond that, or for multi-process serving, use a native engine — and keep this library's exact index in your tests as the recall oracle.

**Is my data format locked in?**
No. Persistence is plain JSON with a documented schema (see above), and `entries()` exports live `(id, vector, metadata)` triples for migration.

## Running the tests

```bash
PYTHONPATH=src:. python3 -m unittest discover -s tests
```

129 tests (22 original v0.1 tests, unchanged, plus 107 v2.0 tests): hand-computed exact orderings, seeded randomized comparisons of HNSW/IVF/int8/filtered/persisted paths against the exact reference, quantization error bounds, tombstone/compact equivalence vs freshly built indexes, persistence round-trips, and the full edge-case policy. CI content lives in `ci/tests.yml` (GitHub Actions, Python 3.11/3.12).

## Project layout

```text
src/vector_search_lite/
    __init__.py      public exports, __version__ = "2.0.0"
    distances.py     cosine / inner-product / L2 (smaller = closer)
    validation.py    shared edge-case policy (dim, k, NaN/inf, metadata)
    filters.py       metadata filter specs and matching
    stats.py         IndexStats + deterministic memory estimates
    brute_force.py   exact kNN index (the recall oracle)
    hnsw.py          HNSW approximate index
    ivf.py           IVF index (seeded k-means + inverted lists)
    quantization.py  ScalarQuantizer + QuantizedIndex (int8)
    persistence.py   JSON save/load for every index type
    recall.py        recall@k evaluation helpers
    types.py         SearchResult
tests/
    test_vector_search_lite.py   original v0.1 suite (22 tests)
    test_v2_features.py          v2.0 suite (107 tests)
examples/demo.py         deterministic demo (output quoted above)
benchmarks/bench.py      build / latency / recall / quantization-error bench
llms.txt                 machine-readable summary for LLM tooling
ci/tests.yml             GitHub Actions workflow content
```

## License

MIT — see [LICENSE](LICENSE). Changelog: [CHANGELOG.md](CHANGELOG.md).
