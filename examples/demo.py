"""Demo: exact, HNSW, IVF and int8 search, filters, persistence, stats.

Run from the repository root:

    PYTHONPATH=src python examples/demo.py

Fully deterministic (seeded); the README quotes this output verbatim.
"""

import random
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from vector_search_lite import (
    BruteForceIndex,
    HNSWIndex,
    IVFIndex,
    QuantizedIndex,
    evaluate_recall,
)


def main() -> None:
    # --- Small hand-checkable example (cosine) ---
    exact = BruteForceIndex(dim=3, metric="cosine")
    exact.add("apple", [1.0, 0.0, 0.0], {"kind": "fruit", "price": 3})
    exact.add("banana", [0.9, 0.1, 0.0], {"kind": "fruit", "price": 2})
    exact.add("car", [0.0, 0.0, 1.0], {"kind": "vehicle", "price": 9000})

    print("Exact search for [1, 0, 0] (k=2):")
    for hit in exact.search([1.0, 0.0, 0.0], k=2):
        print(f"  {hit.id}: distance={hit.distance:.6f} metadata={hit.metadata}")

    print("\nFiltered exact search, kind=fruit and price<=3 (k=2):")
    for hit in exact.search([1.0, 0.0, 0.0], k=2, filter={"kind": "fruit", "price": {"lte": 3}}):
        print(f"  {hit.id}: distance={hit.distance:.6f} metadata={hit.metadata}")

    # --- Four indexes on the same random data + recall self-checks ---
    rng = random.Random(7)
    dim = 16
    vectors = {
        f"v{i}": [rng.gauss(0.0, 1.0) for _ in range(dim)] for i in range(300)
    }
    queries = [[rng.gauss(0.0, 1.0) for _ in range(dim)] for _ in range(20)]
    items = [(vid, vec, {"parity": i % 2}) for i, (vid, vec) in enumerate(vectors.items())]

    brute = BruteForceIndex(dim=dim, metric="cosine")
    hnsw = HNSWIndex(dim=dim, metric="cosine", M=16, ef_construction=200, ef_search=50)
    ivf = IVFIndex(dim=dim, metric="cosine", nlist=12, nprobe=3, seed=42)
    quant = QuantizedIndex(dim=dim, metric="cosine")
    for index in (brute, hnsw, ivf, quant):
        index.add_many(items)
    ivf.train()

    print("\nExact search for query 0 (k=5):")
    for hit in brute.search(queries[0], k=5):
        print(f"  {hit.id}: distance={hit.distance:.6f}")

    print("\nHNSW search for query 0 (k=5):")
    for hit in hnsw.search(queries[0], k=5):
        print(f"  {hit.id}: distance={hit.distance:.6f}")

    print("\nIVF search for query 0 (k=5, nprobe=3 of 12):")
    for hit in ivf.search(queries[0], k=5):
        print(f"  {hit.id}: distance={hit.distance:.6f}")

    print("\nInt8-quantized search for query 0 (k=5):")
    for hit in quant.search(queries[0], k=5):
        print(f"  {hit.id}: distance={hit.distance:.6f}")

    print(f"\nHNSW recall@10 over {len(queries)} queries: {evaluate_recall(hnsw, brute, queries, k=10):.4f}")
    print(f"IVF recall@10 over {len(queries)} queries: {evaluate_recall(ivf, brute, queries, k=10):.4f}")
    print(f"Int8 recall@10 over {len(queries)} queries: {evaluate_recall(quant, brute, queries, k=10):.4f}")

    report = quant.error_report(list(vectors.values()))
    print(f"\nQuantization mean_abs_error: {report['mean_abs_error']:.6f}")
    print(f"Quantization max_abs_error: {report['max_abs_error']:.6f}")

    # --- Delete + compact, persistence round-trip, stats ---
    top_id = brute.search(queries[0], k=1)[0].id
    brute.delete(top_id)
    print(f"\nDeleted {top_id}; new exact top-1: {brute.search(queries[0], k=1)[0].id}")
    print(f"compact() dropped {brute.compact()} tombstone(s); live size: {len(brute)}")

    with tempfile.TemporaryDirectory() as tmp:
        path = str(Path(tmp) / "ivf.json")
        ivf.save(path)
        loaded = IVFIndex.load(path)
        same = [r.id for r in loaded.search(queries[0], k=5)] == [
            r.id for r in ivf.search(queries[0], k=5)
        ]
        print(f"\nIVF save/load round-trip identical top-5: {same}")

    stats = hnsw.stats()
    print(
        f"\nHNSW stats: size={stats.size} dim={stats.dim} "
        f"edges={stats.extra['edges']} max_level={stats.extra['max_level']} "
        f"memory_estimate_bytes={stats.memory_estimate_bytes}"
    )
    qstats = quant.stats()
    print(
        f"Int8 stats: size={qstats.size} memory_estimate_bytes={qstats.memory_estimate_bytes} "
        f"(float64 equivalent {qstats.extra['float64_equivalent_bytes']})"
    )


if __name__ == "__main__":
    main()
