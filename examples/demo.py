"""Demo: exact search, HNSW search, and recall evaluation.

Run from the repository root:

    PYTHONPATH=src python examples/demo.py
"""

import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from vector_search_lite import BruteForceIndex, HNSWIndex, evaluate_recall


def main() -> None:
    # --- Small hand-checkable example (cosine) ---
    exact = BruteForceIndex(dim=3, metric="cosine")
    exact.add("apple", [1.0, 0.0, 0.0], {"kind": "fruit"})
    exact.add("banana", [0.9, 0.1, 0.0], {"kind": "fruit"})
    exact.add("car", [0.0, 0.0, 1.0], {"kind": "vehicle"})

    print("Exact search for [1, 0, 0] (k=2):")
    for hit in exact.search([1.0, 0.0, 0.0], k=2):
        print(f"  {hit.id}: distance={hit.distance:.6f} metadata={hit.metadata}")

    # --- HNSW on random data + recall self-check ---
    rng = random.Random(7)
    dim = 16
    vectors = {
        f"v{i}": [rng.gauss(0.0, 1.0) for _ in range(dim)] for i in range(300)
    }
    queries = [[rng.gauss(0.0, 1.0) for _ in range(dim)] for _ in range(20)]

    brute = BruteForceIndex(dim=dim, metric="cosine")
    hnsw = HNSWIndex(dim=dim, metric="cosine", M=16, ef_construction=200, ef_search=50)
    for vid, vec in vectors.items():
        brute.add(vid, vec)
        hnsw.add(vid, vec)

    print("\nHNSW search for query 0 (k=5):")
    for hit in hnsw.search(queries[0], k=5):
        print(f"  {hit.id}: distance={hit.distance:.6f}")

    print("\nExact search for query 0 (k=5):")
    for hit in brute.search(queries[0], k=5):
        print(f"  {hit.id}: distance={hit.distance:.6f}")

    recall = evaluate_recall(hnsw, brute, queries, k=10)
    print(f"\nHNSW recall@10 over {len(queries)} queries: {recall:.4f}")


if __name__ == "__main__":
    main()
