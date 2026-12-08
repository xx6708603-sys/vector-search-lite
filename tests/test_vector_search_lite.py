import math
import random
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from vector_search_lite import (
    BruteForceIndex,
    HNSWIndex,
    cosine_distance,
    evaluate_recall,
    inner_product_distance,
    l2_distance,
    recall_at_k,
)


class TestDistances(unittest.TestCase):
    def test_cosine_hand_computed(self):
        # Identical direction -> distance 0; orthogonal -> 1; opposite -> 2.
        self.assertAlmostEqual(cosine_distance([1, 0], [1, 0]), 0.0)
        self.assertAlmostEqual(cosine_distance([1, 0], [0, 1]), 1.0)
        self.assertAlmostEqual(cosine_distance([1, 0], [-1, 0]), 2.0)
        # cos([1,1],[1,0]) = 1/sqrt(2)
        self.assertAlmostEqual(
            cosine_distance([1, 1], [1, 0]), 1 - 1 / math.sqrt(2)
        )

    def test_l2_hand_computed(self):
        self.assertAlmostEqual(l2_distance([0, 0], [3, 4]), 5.0)
        self.assertAlmostEqual(l2_distance([1, 2], [1, 2]), 0.0)

    def test_inner_product_hand_computed(self):
        self.assertAlmostEqual(inner_product_distance([1, 2], [3, 4]), -11.0)

    def test_distance_dim_mismatch(self):
        with self.assertRaises(ValueError):
            cosine_distance([1, 0], [1, 0, 0])


class TestBruteForce(unittest.TestCase):
    def test_exact_l2_ordering_hand_computed(self):
        index = BruteForceIndex(dim=2, metric="l2")
        index.add("a", [0.0, 0.0])
        index.add("b", [3.0, 4.0])  # distance 5 from origin
        index.add("c", [1.0, 0.0])  # distance 1
        index.add("d", [0.0, 2.0])  # distance 2
        results = index.search([0.0, 0.0], k=4)
        self.assertEqual([r.id for r in results], ["a", "c", "d", "b"])
        self.assertAlmostEqual(results[0].distance, 0.0)
        self.assertAlmostEqual(results[1].distance, 1.0)
        self.assertAlmostEqual(results[2].distance, 2.0)
        self.assertAlmostEqual(results[3].distance, 5.0)

    def test_exact_cosine_ordering(self):
        index = BruteForceIndex(dim=3, metric="cosine")
        index.add("x", [1.0, 0.0, 0.0])
        index.add("y", [0.0, 1.0, 0.0])
        index.add("near_x", [0.9, 0.1, 0.0])
        results = index.search([1.0, 0.0, 0.0], k=3)
        self.assertEqual([r.id for r in results], ["x", "near_x", "y"])

    def test_exact_inner_product_ordering(self):
        index = BruteForceIndex(dim=2, metric="ip")
        index.add("small", [1.0, 0.0])
        index.add("big", [5.0, 0.0])
        index.add("neg", [-1.0, 0.0])
        results = index.search([1.0, 0.0], k=3)
        self.assertEqual([r.id for r in results], ["big", "small", "neg"])

    def test_metadata_returned(self):
        index = BruteForceIndex(dim=2, metric="l2")
        index.add("doc1", [1.0, 1.0], {"title": "Hello"})
        results = index.search([1.0, 1.0], k=1)
        self.assertEqual(results[0].metadata, {"title": "Hello"})

    def test_empty_index(self):
        index = BruteForceIndex(dim=4, metric="cosine")
        self.assertEqual(index.search([1.0, 0.0, 0.0, 0.0], k=5), [])

    def test_k_larger_than_index(self):
        index = BruteForceIndex(dim=2, metric="l2")
        index.add("a", [0.0, 0.0])
        index.add("b", [1.0, 1.0])
        results = index.search([0.0, 0.0], k=100)
        self.assertEqual(len(results), 2)

    def test_dim_mismatch_add_and_search(self):
        index = BruteForceIndex(dim=3, metric="l2")
        with self.assertRaises(ValueError):
            index.add("bad", [1.0, 2.0])
        index.add("ok", [1.0, 2.0, 3.0])
        with self.assertRaises(ValueError):
            index.search([1.0, 2.0], k=1)

    def test_invalid_k_and_metric(self):
        with self.assertRaises(ValueError):
            BruteForceIndex(dim=2, metric="manhattan")
        index = BruteForceIndex(dim=2)
        index.add("a", [0.0, 0.0])
        with self.assertRaises(ValueError):
            index.search([0.0, 0.0], k=0)


class TestHNSW(unittest.TestCase):
    def _build_pair(self, n=300, dim=16, seed=7, metric="cosine"):
        rng = random.Random(seed)
        vectors = {f"v{i}": [rng.gauss(0, 1) for _ in range(dim)] for i in range(n)}
        queries = [[rng.gauss(0, 1) for _ in range(dim)] for _ in range(20)]
        brute = BruteForceIndex(dim=dim, metric=metric)
        hnsw = HNSWIndex(
            dim=dim, metric=metric, M=16, ef_construction=200, ef_search=50, seed=42
        )
        for vid, vec in vectors.items():
            brute.add(vid, vec)
            hnsw.add(vid, vec)
        return brute, hnsw, queries

    def test_hnsw_recall_at_10(self):
        brute, hnsw, queries = self._build_pair()
        recall = evaluate_recall(hnsw, brute, queries, k=10)
        self.assertGreaterEqual(recall, 0.8)

    def test_hnsw_recall_l2(self):
        brute, hnsw, queries = self._build_pair(metric="l2")
        recall = evaluate_recall(hnsw, brute, queries, k=10)
        self.assertGreaterEqual(recall, 0.8)

    def test_hnsw_empty_index(self):
        hnsw = HNSWIndex(dim=4, metric="cosine")
        self.assertEqual(hnsw.search([1.0, 0.0, 0.0, 0.0], k=5), [])

    def test_hnsw_k_larger_than_index(self):
        hnsw = HNSWIndex(dim=2, metric="l2")
        hnsw.add("a", [0.0, 0.0])
        hnsw.add("b", [1.0, 0.0])
        results = hnsw.search([0.0, 0.0], k=50)
        self.assertEqual(len(results), 2)
        self.assertEqual(results[0].id, "a")

    def test_hnsw_dim_mismatch(self):
        hnsw = HNSWIndex(dim=3)
        with self.assertRaises(ValueError):
            hnsw.add("bad", [1.0, 2.0])
        hnsw.add("ok", [1.0, 0.0, 0.0])
        with self.assertRaises(ValueError):
            hnsw.search([1.0, 0.0], k=1)

    def test_hnsw_incremental_insert(self):
        hnsw = HNSWIndex(dim=3, metric="l2")
        hnsw.add("first", [0.0, 0.0, 0.0])
        first = hnsw.search([0.0, 0.0, 0.0], k=1)
        self.assertEqual(first[0].id, "first")
        # Insert a much closer point after the index already exists.
        hnsw.add("closer", [0.1, 0.0, 0.0], {"note": "added later"})
        results = hnsw.search([0.1, 0.0, 0.0], k=2)
        self.assertEqual(results[0].id, "closer")
        self.assertEqual(results[0].metadata, {"note": "added later"})
        self.assertEqual(len(hnsw), 2)

    def test_hnsw_self_search_finds_itself(self):
        hnsw = HNSWIndex(dim=4, metric="cosine")
        hnsw.add("target", [1.0, 2.0, 3.0, 4.0])
        hnsw.add("other", [4.0, 3.0, 2.0, 1.0])
        results = hnsw.search([1.0, 2.0, 3.0, 4.0], k=1)
        self.assertEqual(results[0].id, "target")
        self.assertAlmostEqual(results[0].distance, 0.0, places=6)

    def test_hnsw_multilayer_built(self):
        _, hnsw, _ = self._build_pair(n=200)
        # With 200 nodes and M=16, upper layers should exist with seed 42.
        self.assertGreaterEqual(hnsw.max_level, 1)

    def test_hnsw_ef_search_override(self):
        brute, hnsw, queries = self._build_pair()
        results = hnsw.search(queries[0], k=5, ef_search=100)
        self.assertEqual(len(results), 5)


class TestRecall(unittest.TestCase):
    def test_recall_at_k_hand_computed(self):
        class R:
            def __init__(self, id):
                self.id = id

        exact = [R("a"), R("b"), R("c"), R("d")]
        approx = [R("b"), R("a"), R("x"), R("y")]
        self.assertAlmostEqual(recall_at_k(approx, exact, k=4), 0.5)
        self.assertAlmostEqual(recall_at_k(exact, exact, k=4), 1.0)
        self.assertAlmostEqual(recall_at_k([], exact, k=4), 0.0)


if __name__ == "__main__":
    unittest.main()
