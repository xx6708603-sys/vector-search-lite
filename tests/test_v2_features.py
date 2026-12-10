"""v2.0.0 feature tests: IVF, quantization, persistence, filters,
tombstones, batch APIs, stats, and seeded randomized comparisons
against the exact brute-force reference.

Run: PYTHONPATH=src:. python3 -m unittest discover -s tests
"""

import json
import math
import random
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from vector_search_lite import (
    BruteForceIndex,
    HNSWIndex,
    IVFIndex,
    QuantizedIndex,
    ScalarQuantizer,
    evaluate_recall,
    load_index,
    matches_filter,
    measure_quantization_error,
    recall_at_k,
    save_index,
    validate_filter,
)


def make_data(n=120, dim=8, seed=11):
    rng = random.Random(seed)
    data = []
    for i in range(n):
        vec = [rng.gauss(0, 1) for _ in range(dim)]
        meta = {"kind": "a" if i % 3 else "b", "price": i, "grp": i % 5}
        data.append((f"v{i}", vec, meta))
    queries = [[rng.gauss(0, 1) for _ in range(dim)] for _ in range(10)]
    return data, queries


def make_clustered(n_per=30, dim=6, clusters=5, seed=5):
    rng = random.Random(seed)
    centers = [[rng.uniform(-4, 4) for _ in range(dim)] for _ in range(clusters)]
    data = []
    for c, center in enumerate(centers):
        for j in range(n_per):
            vec = [x + rng.gauss(0, 0.25) for x in center]
            data.append((f"c{c}_{j}", vec, {"cluster": c}))
    queries = [[x + rng.gauss(0, 0.25) for x in centers[i % clusters]] for i in range(10)]
    return data, queries


class TestValidationEdges(unittest.TestCase):
    def test_nan_add_rejected_all_indexes(self):
        for index in (BruteForceIndex(3), HNSWIndex(3), IVFIndex(3), QuantizedIndex(3, value_range=(-1, 1))):
            with self.assertRaises(ValueError):
                index.add("x", [float("nan"), 0.0, 0.0])

    def test_inf_add_rejected(self):
        index = BruteForceIndex(2)
        with self.assertRaises(ValueError):
            index.add("x", [float("inf"), 0.0])
        with self.assertRaises(ValueError):
            index.add("x", [0.0, float("-inf")])

    def test_nan_query_rejected(self):
        index = BruteForceIndex(2)
        index.add("a", [1.0, 0.0])
        with self.assertRaises(ValueError):
            index.search([float("nan"), 0.0], k=1)

    def test_inf_query_rejected_hnsw(self):
        index = HNSWIndex(2)
        index.add("a", [1.0, 0.0])
        with self.assertRaises(ValueError):
            index.search([float("inf"), 0.0], k=1)

    def test_non_numeric_component_rejected(self):
        index = BruteForceIndex(2)
        with self.assertRaises(ValueError):
            index.add("x", ["a", 0.0])

    def test_k_zero_and_negative_rejected(self):
        index = BruteForceIndex(2)
        index.add("a", [0.0, 0.0])
        for bad_k in (0, -1):
            with self.assertRaises(ValueError):
                index.search([0.0, 0.0], k=bad_k)

    def test_k_non_int_rejected(self):
        index = BruteForceIndex(2)
        index.add("a", [0.0, 0.0])
        with self.assertRaises(ValueError):
            index.search([0.0, 0.0], k=1.5)

    def test_dim_must_be_positive_int(self):
        for bad in (0, -3, 2.5, "3"):
            with self.assertRaises(ValueError):
                BruteForceIndex(bad)

    def test_empty_index_search_all_types(self):
        q = [1.0, 0.0, 0.0]
        self.assertEqual(BruteForceIndex(3).search(q, k=5), [])
        self.assertEqual(HNSWIndex(3).search(q, k=5), [])
        self.assertEqual(IVFIndex(3).search(q, k=5), [])
        self.assertEqual(QuantizedIndex(3, value_range=(-1, 1)).search(q, k=5), [])

    def test_k_larger_than_size_all_types(self):
        data, _ = make_data(n=5, dim=4, seed=3)
        for index in (BruteForceIndex(4), HNSWIndex(4), IVFIndex(4, nlist=2), QuantizedIndex(4)):
            index.add_many(data)
            self.assertEqual(len(index.search(data[0][1], k=100)), 5)

    def test_metadata_must_be_dict(self):
        index = BruteForceIndex(2)
        with self.assertRaises(ValueError):
            index.add("x", [0.0, 0.0], metadata="nope")

    def test_distance_functions_reject_nan(self):
        from vector_search_lite import cosine_distance, l2_distance

        with self.assertRaises(ValueError):
            cosine_distance([float("nan"), 0.0], [1.0, 0.0])
        with self.assertRaises(ValueError):
            l2_distance([1.0, float("inf")], [1.0, 0.0])


class TestFilters(unittest.TestCase):
    def test_equality(self):
        self.assertTrue(matches_filter({"kind": "a"}, {"kind": "a"}))
        self.assertFalse(matches_filter({"kind": "b"}, {"kind": "a"}))

    def test_none_matches_all(self):
        self.assertTrue(matches_filter({}, None))
        self.assertTrue(matches_filter({"x": 1}, None))

    def test_range_inclusive_bounds(self):
        self.assertTrue(matches_filter({"price": 10}, {"price": (10, 20)}))
        self.assertTrue(matches_filter({"price": 20}, {"price": (10, 20)}))
        self.assertFalse(matches_filter({"price": 21}, {"price": (10, 20)}))

    def test_membership_list(self):
        self.assertTrue(matches_filter({"kind": "b"}, {"kind": ["a", "b"]}))
        self.assertFalse(matches_filter({"kind": "c"}, {"kind": ["a", "b"]}))

    def test_operators_gt_gte_lt_lte(self):
        meta = {"price": 15}
        self.assertTrue(matches_filter(meta, {"price": {"gt": 10}}))
        self.assertTrue(matches_filter(meta, {"price": {"gte": 15}}))
        self.assertTrue(matches_filter(meta, {"price": {"lt": 20}}))
        self.assertTrue(matches_filter(meta, {"price": {"lte": 15}}))
        self.assertFalse(matches_filter(meta, {"price": {"gt": 15}}))

    def test_operators_ne_in_not_in(self):
        meta = {"kind": "a"}
        self.assertTrue(matches_filter(meta, {"kind": {"ne": "b"}}))
        self.assertTrue(matches_filter(meta, {"kind": {"in": ["a", "c"]}}))
        self.assertTrue(matches_filter(meta, {"kind": {"not_in": ["b", "c"]}}))
        self.assertFalse(matches_filter(meta, {"kind": {"in": ["b"]}}))

    def test_missing_key_fails_except_exists_false(self):
        self.assertFalse(matches_filter({}, {"kind": "a"}))
        self.assertFalse(matches_filter({}, {"kind": {"ne": "a"}}))
        self.assertTrue(matches_filter({}, {"kind": {"exists": False}}))
        self.assertFalse(matches_filter({"kind": "a"}, {"kind": {"exists": False}}))
        self.assertTrue(matches_filter({"kind": "a"}, {"kind": {"exists": True}}))

    def test_callable_filter(self):
        spec = lambda m: m.get("price", 0) > 5
        self.assertTrue(matches_filter({"price": 9}, spec))
        self.assertFalse(matches_filter({"price": 1}, spec))

    def test_list_of_specs_is_and(self):
        spec = [{"kind": "a"}, {"price": {"gte": 10}}]
        self.assertTrue(matches_filter({"kind": "a", "price": 12}, spec))
        self.assertFalse(matches_filter({"kind": "a", "price": 2}, spec))

    def test_incompatible_type_comparison_fails_not_raises(self):
        self.assertFalse(matches_filter({"price": "cheap"}, {"price": {"gt": 10}}))

    def test_validate_filter_rejects_unknown_operator(self):
        with self.assertRaises(ValueError):
            validate_filter({"price": {"between": [1, 2]}})

    def test_validate_filter_rejects_bad_range(self):
        with self.assertRaises(ValueError):
            validate_filter({"price": (20, 10)})
        with self.assertRaises(ValueError):
            validate_filter({"price": (1, 2, 3)})

    def test_validate_filter_rejects_bad_spec_type(self):
        with self.assertRaises(ValueError):
            validate_filter("kind=a")

    def test_search_with_invalid_filter_raises(self):
        index = BruteForceIndex(2)
        index.add("a", [0.0, 0.0], {"price": 1})
        with self.assertRaises(ValueError):
            index.search([0.0, 0.0], k=1, filter={"price": {"nope": 1}})


class TestBruteForceV2(unittest.TestCase):
    def setUp(self):
        self.data, self.queries = make_data(n=60, dim=6, seed=21)
        self.index = BruteForceIndex(6, metric="l2")
        self.index.add_many(self.data)

    def test_add_many_returns_count(self):
        index = BruteForceIndex(2)
        self.assertEqual(index.add_many([("a", [0.0, 0.0]), ("b", [1.0, 1.0], {"x": 1})]), 2)

    def test_add_many_bad_item_raises(self):
        index = BruteForceIndex(2)
        with self.assertRaises(ValueError):
            index.add_many([("a", [0.0, 0.0], {}, "extra")])

    def test_duplicate_id_upsert_replaces(self):
        index = BruteForceIndex(2, metric="l2")
        index.add("a", [0.0, 0.0])
        index.add("a", [10.0, 0.0], {"v": 2})
        self.assertEqual(len(index), 1)
        self.assertEqual(index.get("a"), (10.0, 0.0))
        self.assertEqual(index.get_metadata("a"), {"v": 2})

    def test_update_missing_raises_key_error(self):
        with self.assertRaises(KeyError):
            self.index.update("missing", [0.0] * 6)

    def test_update_keeps_metadata_when_none(self):
        vid, vec, meta = self.data[0]
        self.index.update(vid, [9.0] * 6)
        self.assertEqual(self.index.get(vid), (9.0,) * 6)
        self.assertEqual(self.index.get_metadata(vid), meta)

    def test_delete_tombstone_semantics(self):
        vid = self.data[0][0]
        self.assertTrue(self.index.delete(vid))
        self.assertFalse(self.index.delete(vid))
        self.assertNotIn(vid, self.index)
        self.assertIsNone(self.index.get(vid))
        self.assertEqual(len(self.index), 59)
        results = self.index.search(self.data[0][1], k=60)
        self.assertNotIn(vid, [r.id for r in results])

    def test_delete_missing_returns_false(self):
        self.assertFalse(self.index.delete("nope"))

    def test_compact_drops_tombstones_and_is_idempotent(self):
        for vid, _, _ in self.data[:5]:
            self.index.delete(vid)
        self.assertEqual(self.index.compact(), 5)
        self.assertEqual(self.index.compact(), 0)
        self.assertEqual(self.index.stats().tombstones, 0)
        self.assertEqual(len(self.index), 55)

    def test_readd_after_delete_revives(self):
        vid, vec, meta = self.data[0]
        self.index.delete(vid)
        self.index.add(vid, vec, meta)
        self.assertIn(vid, self.index)
        self.assertEqual(self.index.stats().tombstones, 0)

    def test_remove_is_physical(self):
        vid = self.data[0][0]
        self.assertTrue(self.index.remove(vid))
        self.assertEqual(self.index.stats().extra["stored_entries"], 59)
        self.assertFalse(self.index.remove(vid))

    def test_search_many_order_and_empty(self):
        results = self.index.search_many(self.queries[:3], k=4)
        self.assertEqual(len(results), 3)
        for got, q in zip(results, self.queries[:3]):
            self.assertEqual([r.id for r in got], [r.id for r in self.index.search(q, k=4)])
        self.assertEqual(self.index.search_many([], k=4), [])

    def test_stats_fields(self):
        stats = self.index.stats()
        self.assertEqual(stats.index_type, "brute_force")
        self.assertEqual(stats.size, 60)
        self.assertEqual(stats.dim, 6)
        self.assertEqual(stats.metric, "l2")
        self.assertGreater(stats.memory_estimate_bytes, 0)
        self.assertEqual(stats.as_dict()["size"], 60)

    def test_ids_and_entries(self):
        self.assertEqual(self.index.ids()[0], self.data[0][0])
        entries = self.index.entries()
        self.assertEqual(len(entries), 60)
        self.assertEqual(entries[0][2], self.data[0][2])

    def test_filtered_search_exact_vs_manual(self):
        q = self.queries[0]
        spec = {"kind": "a", "price": {"gte": 20}}
        got = self.index.search(q, k=10, filter=spec)
        manual = BruteForceIndex(6, metric="l2")
        manual.add_many([d for d in self.data if d[2]["kind"] == "a" and d[2]["price"] >= 20])
        expected = manual.search(q, k=10)
        self.assertEqual([r.id for r in got], [r.id for r in expected])
        for r in got:
            self.assertEqual(r.metadata["kind"], "a")
            self.assertGreaterEqual(r.metadata["price"], 20)


class TestHNSWV2(unittest.TestCase):
    def setUp(self):
        self.data, self.queries = make_data(n=120, dim=8, seed=31)
        self.hnsw = HNSWIndex(8, metric="cosine", M=8, ef_construction=80, ef_search=50, seed=42)
        self.hnsw.add_many(self.data)
        self.brute = BruteForceIndex(8, metric="cosine")
        self.brute.add_many(self.data)

    def test_delete_excludes_from_search(self):
        target = self.brute.search(self.queries[0], k=1)[0].id
        self.assertTrue(self.hnsw.delete(target))
        self.assertNotIn(target, [r.id for r in self.hnsw.search(self.queries[0], k=10)])
        self.assertEqual(len(self.hnsw), 119)

    def test_compact_matches_fresh_index(self):
        for vid, _, _ in self.data[::7]:
            self.hnsw.delete(vid)
        dropped = self.hnsw.compact()
        self.assertGreater(dropped, 0)
        fresh = HNSWIndex(8, metric="cosine", M=8, ef_construction=80, ef_search=50, seed=42)
        fresh.add_many(self.hnsw.entries())
        for q in self.queries[:5]:
            self.assertEqual(
                [r.id for r in self.hnsw.search(q, k=10)],
                [r.id for r in fresh.search(q, k=10)],
            )

    def test_update_repositions(self):
        vid = self.data[0][0]
        self.hnsw.update(vid, self.queries[0])
        top = self.hnsw.search(self.queries[0], k=1)[0]
        self.assertEqual(top.id, vid)
        self.assertAlmostEqual(top.distance, 0.0, places=6)

    def test_update_missing_raises(self):
        with self.assertRaises(KeyError):
            self.hnsw.update("nope", [0.0] * 8)

    def test_remove_physical(self):
        vid = self.data[0][0]
        self.assertTrue(self.hnsw.remove(vid))
        self.assertFalse(self.hnsw.remove(vid))
        self.assertEqual(self.hnsw.stats().extra["stored_entries"], 119)

    def test_filtered_search_equals_brute_filtered(self):
        spec = {"kind": "b", "price": (10, 90)}
        for q in self.queries[:4]:
            got = self.hnsw.search(q, k=8, filter=spec)
            expected = self.brute.search(q, k=8, filter=spec)
            self.assertEqual([r.id for r in got], [r.id for r in expected])

    def test_search_many(self):
        results = self.hnsw.search_many(self.queries[:3], k=5)
        self.assertEqual(len(results), 3)
        self.assertTrue(all(len(r) == 5 for r in results))

    def test_invalid_ef_search_raises(self):
        with self.assertRaises(ValueError):
            self.hnsw.search(self.queries[0], k=5, ef_search=0)

    def test_stats_has_edges(self):
        stats = self.hnsw.stats()
        self.assertEqual(stats.index_type, "hnsw")
        self.assertGreater(stats.extra["edges"], 0)
        self.assertEqual(stats.extra["M"], 8)

    def test_add_many_count(self):
        index = HNSWIndex(2)
        self.assertEqual(index.add_many([("a", [0.0, 0.0]), ("b", [1.0, 0.0])]), 2)


class TestIVF(unittest.TestCase):
    def setUp(self):
        self.data, self.queries = make_clustered()
        self.ivf = IVFIndex(6, metric="l2", nlist=5, nprobe=5, seed=42)
        self.ivf.add_many(self.data)
        self.brute = BruteForceIndex(6, metric="l2")
        self.brute.add_many(self.data)

    def test_full_probe_is_exact(self):
        for q in self.queries[:5]:
            got = self.ivf.search(q, k=10, nprobe=5)
            expected = self.brute.search(q, k=10)
            self.assertEqual([r.id for r in got], [r.id for r in expected])

    def test_auto_train_on_first_search(self):
        ivf = IVFIndex(6, metric="l2", nlist=5, seed=42)
        ivf.add_many(self.data)
        self.assertFalse(ivf.trained)
        ivf.search(self.queries[0], k=5)
        self.assertTrue(ivf.trained)

    def test_train_empty_raises(self):
        with self.assertRaises(ValueError):
            IVFIndex(4).train()

    def test_nlist_shrinks_to_data_size(self):
        ivf = IVFIndex(4, nlist=50)
        ivf.add_many(make_data(n=7, dim=4, seed=2)[0])
        self.assertEqual(ivf.train(), 7)
        self.assertEqual(ivf.effective_nlist, 7)

    def test_deterministic_training_same_seed(self):
        a = IVFIndex(6, metric="l2", nlist=5, seed=99)
        b = IVFIndex(6, metric="l2", nlist=5, seed=99)
        a.add_many(self.data)
        b.add_many(self.data)
        a.train()
        b.train()
        self.assertEqual(a.centroids, b.centroids)

    def test_list_sizes_sum_to_size(self):
        self.ivf.train()
        self.assertEqual(sum(self.ivf.list_sizes()), len(self.ivf))

    def test_add_after_train_is_searchable(self):
        self.ivf.train()
        self.ivf.add("new", self.queries[0], {"cluster": 0})
        top = self.ivf.search(self.queries[0], k=1, nprobe=5)[0]
        self.assertEqual(top.id, "new")

    def test_nprobe_clamped_above_nlist(self):
        results = self.ivf.search(self.queries[0], k=5, nprobe=1000)
        self.assertEqual(len(results), 5)

    def test_invalid_nlist_nprobe(self):
        with self.assertRaises(ValueError):
            IVFIndex(4, nlist=0)
        with self.assertRaises(ValueError):
            IVFIndex(4, nprobe=0)
        with self.assertRaises(ValueError):
            self.ivf.search(self.queries[0], k=5, nprobe=0)

    def test_delete_and_compact_matches_fresh(self):
        self.ivf.train()
        for vid, _, _ in self.data[::9]:
            self.ivf.delete(vid)
        self.ivf.compact()
        fresh = IVFIndex(6, metric="l2", nlist=5, nprobe=5, seed=42)
        fresh.add_many(self.ivf.entries())
        fresh.train()
        for q in self.queries[:4]:
            self.assertEqual(
                [r.id for r in self.ivf.search(q, k=10)],
                [r.id for r in fresh.search(q, k=10)],
            )

    def test_filtered_full_probe_equals_brute(self):
        spec = {"cluster": 2}
        got = self.ivf.search(self.queries[0], k=10, nprobe=5, filter=spec)
        expected = self.brute.search(self.queries[0], k=10, filter=spec)
        self.assertEqual([r.id for r in got], [r.id for r in expected])

    def test_update_moves_entry(self):
        self.ivf.train()
        vid = self.data[0][0]
        self.ivf.update(vid, self.queries[1])
        top = self.ivf.search(self.queries[1], k=1, nprobe=5)[0]
        self.assertEqual(top.id, vid)

    def test_cosine_and_ip_full_probe_exact(self):
        data, queries = make_data(n=80, dim=6, seed=8)
        for metric in ("cosine", "ip"):
            ivf = IVFIndex(6, metric=metric, nlist=6, nprobe=6)
            ivf.add_many(data)
            brute = BruteForceIndex(6, metric=metric)
            brute.add_many(data)
            self.assertEqual(
                [r.id for r in ivf.search(queries[0], k=10)],
                [r.id for r in brute.search(queries[0], k=10)],
            )

    def test_stats(self):
        self.ivf.train()
        stats = self.ivf.stats()
        self.assertEqual(stats.index_type, "ivf")
        self.assertTrue(stats.extra["trained"])
        self.assertEqual(stats.extra["effective_nlist"], 5)
        self.assertEqual(len(stats.extra["list_sizes"]), 5)

    def test_search_many(self):
        results = self.ivf.search_many(self.queries[:3], k=5)
        self.assertEqual(len(results), 3)

    def test_recall_partial_probe_on_clustered(self):
        recall = evaluate_recall(
            _ProbeAdapter(self.ivf, 2), self.brute, self.queries, k=10
        )
        self.assertGreaterEqual(recall, 0.8)


class _ProbeAdapter:
    """Adapts IVFIndex to the search(query, k=...) protocol with fixed nprobe."""

    def __init__(self, ivf, nprobe):
        self._ivf = ivf
        self._nprobe = nprobe

    def search(self, query, k=10):
        return self._ivf.search(query, k=k, nprobe=self._nprobe)


class TestQuantization(unittest.TestCase):
    def setUp(self):
        self.data, self.queries = make_data(n=100, dim=8, seed=41)
        self.vectors = [v for _, v, _ in self.data]

    def test_encode_bounds(self):
        quantizer = ScalarQuantizer(8).fit(self.vectors)
        for vec in self.vectors[:10]:
            code = quantizer.encode(vec)
            self.assertTrue(all(0 <= c <= 255 for c in code))

    def test_component_error_within_half_step(self):
        quantizer = ScalarQuantizer(8).fit(self.vectors)
        for vec in self.vectors:
            errors = quantizer.component_errors(vec)
            for i, err in enumerate(errors):
                self.assertLessEqual(err, quantizer.max_component_error(i) + 1e-12)

    def test_decode_validates_code(self):
        quantizer = ScalarQuantizer(3, value_range=(-1.0, 1.0))
        with self.assertRaises(ValueError):
            quantizer.decode([0, 256, 0])
        with self.assertRaises(ValueError):
            quantizer.decode([0, 1])

    def test_unfitted_quantizer_raises(self):
        quantizer = ScalarQuantizer(3)
        with self.assertRaises(RuntimeError):
            quantizer.encode([0.0, 0.0, 0.0])

    def test_fit_empty_raises(self):
        with self.assertRaises(ValueError):
            ScalarQuantizer(3).fit([])

    def test_degenerate_dimension_fit(self):
        quantizer = ScalarQuantizer(2).fit([[1.0, 5.0], [2.0, 5.0]])
        decoded = quantizer.decode(quantizer.encode([1.5, 5.0]))
        self.assertAlmostEqual(decoded[1], 5.0, delta=quantizer.step(1))

    def test_out_of_range_clamped(self):
        quantizer = ScalarQuantizer(2, value_range=(0.0, 1.0))
        code = quantizer.encode([5.0, -5.0])
        self.assertEqual(code, (255, 0))

    def test_value_range_validation(self):
        with self.assertRaises(ValueError):
            ScalarQuantizer(2, value_range=(1.0, 1.0))

    def test_quantizer_dict_roundtrip(self):
        quantizer = ScalarQuantizer(8).fit(self.vectors)
        restored = ScalarQuantizer.from_dict(quantizer.to_dict())
        self.assertEqual(restored.encode(self.vectors[0]), quantizer.encode(self.vectors[0]))

    def test_measure_quantization_error(self):
        quantizer = ScalarQuantizer(8).fit(self.vectors)
        report = measure_quantization_error(quantizer, self.vectors)
        self.assertGreater(report["mean_abs_error"], 0.0)
        self.assertLessEqual(report["mean_abs_error"], report["max_abs_error"])
        max_bound = max(quantizer.max_component_error(i) for i in range(8))
        self.assertLessEqual(report["max_abs_error"], max_bound + 1e-12)

    def test_index_requires_fit_for_single_add(self):
        index = QuantizedIndex(8)
        with self.assertRaises(RuntimeError):
            index.add("x", self.vectors[0])

    def test_add_many_auto_fits(self):
        index = QuantizedIndex(8)
        self.assertEqual(index.add_many(self.data), 100)
        self.assertTrue(index.fitted)

    def test_quantized_search_close_to_exact(self):
        index = QuantizedIndex(8, metric="l2")
        index.add_many(self.data)
        brute = BruteForceIndex(8, metric="l2")
        brute.add_many(self.data)
        recall = evaluate_recall(index, brute, self.queries, k=10)
        self.assertGreaterEqual(recall, 0.7)

    def test_l2_distance_error_bound(self):
        index = QuantizedIndex(8, metric="l2")
        index.add_many(self.data)
        bound = math.sqrt(sum(index.quantizer.max_component_error(i) ** 2 for i in range(8)))
        for q in self.queries[:5]:
            for vec in self.vectors[:20]:
                self.assertLessEqual(index.distance_error(q, vec), bound + 1e-9)

    def test_memory_estimate_smaller_than_float(self):
        index = QuantizedIndex(8)
        index.add_many(self.data)
        stats = index.stats()
        self.assertLess(stats.memory_estimate_bytes, stats.extra["float64_equivalent_bytes"])

    def test_delete_compact_update(self):
        index = QuantizedIndex(8)
        index.add_many(self.data)
        vid = self.data[0][0]
        self.assertTrue(index.delete(vid))
        self.assertEqual(index.compact(), 1)
        with self.assertRaises(KeyError):
            index.update(vid, self.vectors[0])
        other = self.data[1][0]
        index.update(other, self.queries[0])
        self.assertEqual(index.search(self.queries[0], k=1)[0].id, other)

    def test_filtered_quantized_vs_dequantized_reference(self):
        index = QuantizedIndex(8, metric="l2")
        index.add_many(self.data)
        reference = BruteForceIndex(8, metric="l2")
        reference.add_many(index.entries())
        spec = {"kind": "a"}
        got = index.search(self.queries[0], k=8, filter=spec)
        expected = reference.search(self.queries[0], k=8, filter=spec)
        self.assertEqual([r.id for r in got], [r.id for r in expected])


class TestPersistence(unittest.TestCase):
    def setUp(self):
        self.data, self.queries = make_data(n=80, dim=6, seed=51)
        self.tmp = tempfile.TemporaryDirectory()
        self.path = str(Path(self.tmp.name) / "index.json")

    def tearDown(self):
        self.tmp.cleanup()

    def _roundtrip(self, index):
        before = [index.search(q, k=8) for q in self.queries[:4]]
        save_index(index, self.path)
        loaded = load_index(self.path)
        after = [loaded.search(q, k=8) for q in self.queries[:4]]
        for b, a in zip(before, after):
            self.assertEqual([r.id for r in b], [r.id for r in a])
            for rb, ra in zip(b, a):
                self.assertAlmostEqual(rb.distance, ra.distance, places=12)
                self.assertEqual(rb.metadata, ra.metadata)
        return loaded

    def test_brute_roundtrip(self):
        index = BruteForceIndex(6, metric="l2")
        index.add_many(self.data)
        loaded = self._roundtrip(index)
        self.assertIsInstance(loaded, BruteForceIndex)

    def test_hnsw_roundtrip_rebuilds_same_graph(self):
        index = HNSWIndex(6, metric="cosine", M=8, ef_construction=80, seed=7)
        index.add_many(self.data)
        loaded = self._roundtrip(index)
        self.assertEqual(loaded.max_level, index.max_level)

    def test_ivf_roundtrip_restores_centroids(self):
        index = IVFIndex(6, metric="l2", nlist=6, nprobe=3, seed=7)
        index.add_many(self.data)
        index.train()
        loaded = self._roundtrip(index)
        self.assertEqual(loaded.centroids, index.centroids)

    def test_quantized_roundtrip_restores_codes(self):
        index = QuantizedIndex(6, metric="l2")
        index.add_many(self.data)
        loaded = self._roundtrip(index)
        self.assertEqual(loaded.code_of(self.data[0][0]), index.code_of(self.data[0][0]))

    def test_per_class_load_type_check(self):
        index = BruteForceIndex(6)
        index.add_many(self.data)
        index.save(self.path)
        self.assertIsInstance(BruteForceIndex.load(self.path), BruteForceIndex)
        with self.assertRaises(ValueError):
            HNSWIndex.load(self.path)

    def test_int_ids_roundtrip(self):
        index = BruteForceIndex(3, metric="l2")
        index.add(7, [1.0, 0.0, 0.0])
        index.add(42, [0.0, 1.0, 0.0])
        index.save(self.path)
        loaded = BruteForceIndex.load(self.path)
        self.assertEqual(loaded.search([1.0, 0.0, 0.0], k=1)[0].id, 7)
        self.assertIn(42, loaded)

    def test_tuple_id_rejected_at_save(self):
        index = BruteForceIndex(2)
        index.add(("a", 1), [0.0, 0.0])
        with self.assertRaises(TypeError):
            index.save(self.path)

    def test_non_serializable_metadata_rejected(self):
        index = BruteForceIndex(2)
        index.add("a", [0.0, 0.0], {"bad": object()})
        with self.assertRaises(TypeError):
            index.save(self.path)

    def test_tombstones_not_persisted(self):
        index = BruteForceIndex(6)
        index.add_many(self.data)
        index.delete(self.data[0][0])
        index.save(self.path)
        loaded = BruteForceIndex.load(self.path)
        self.assertEqual(len(loaded), 79)
        self.assertEqual(loaded.stats().tombstones, 0)

    def test_wrong_format_rejected(self):
        Path(self.path).write_text(json.dumps({"format": "other"}), encoding="utf-8")
        with self.assertRaises(ValueError):
            load_index(self.path)

    def test_invalid_json_rejected(self):
        Path(self.path).write_text("not json", encoding="utf-8")
        with self.assertRaises(ValueError):
            load_index(self.path)

    def test_duplicate_ids_in_file_rejected(self):
        index = BruteForceIndex(2)
        index.add("a", [0.0, 0.0])
        index.save(self.path)
        payload = json.loads(Path(self.path).read_text(encoding="utf-8"))
        payload["entries"].append(dict(payload["entries"][0]))
        Path(self.path).write_text(json.dumps(payload), encoding="utf-8")
        with self.assertRaises(ValueError):
            load_index(self.path)

    def test_save_creates_parent_dirs(self):
        nested = str(Path(self.tmp.name) / "a" / "b" / "index.json")
        index = BruteForceIndex(2)
        index.add("a", [0.0, 0.0])
        index.save(nested)
        self.assertTrue(Path(nested).exists())

    def test_exact_float_fidelity(self):
        index = BruteForceIndex(3, metric="l2")
        tricky = [0.1, 1.0 / 3.0, 123456.789012345]
        index.add("t", tricky)
        index.save(self.path)
        loaded = BruteForceIndex.load(self.path)
        self.assertEqual(loaded.get("t"), tuple(tricky))


class TestRandomizedComparisons(unittest.TestCase):
    """Seeded random 对照: approximate/filtered paths vs exact reference."""

    def test_hnsw_recall_random(self):
        data, queries = make_data(n=200, dim=10, seed=101)
        brute = BruteForceIndex(10, metric="cosine")
        hnsw = HNSWIndex(10, metric="cosine", M=12, ef_construction=120, ef_search=60, seed=3)
        brute.add_many(data)
        hnsw.add_many(data)
        self.assertGreaterEqual(evaluate_recall(hnsw, brute, queries, k=10), 0.85)

    def test_ivf_recall_random_clustered(self):
        data, queries = make_clustered(n_per=40, dim=8, clusters=6, seed=202)
        brute = BruteForceIndex(8, metric="l2")
        brute.add_many(data)
        ivf = IVFIndex(8, metric="l2", nlist=8, nprobe=3, seed=3)
        ivf.add_many(data)
        self.assertGreaterEqual(evaluate_recall(ivf, brute, queries, k=10), 0.8)

    def test_ivf_recall_increases_with_nprobe(self):
        data, queries = make_clustered(n_per=40, dim=8, clusters=6, seed=303)
        brute = BruteForceIndex(8, metric="l2")
        brute.add_many(data)
        ivf = IVFIndex(8, metric="l2", nlist=8, seed=3)
        ivf.add_many(data)
        ivf.train()
        low = evaluate_recall(_ProbeAdapter(ivf, 1), brute, queries, k=10)
        high = evaluate_recall(_ProbeAdapter(ivf, 8), brute, queries, k=10)
        self.assertGreaterEqual(high, low)
        self.assertAlmostEqual(high, 1.0)

    def test_quantized_recall_random(self):
        data, queries = make_data(n=200, dim=12, seed=404)
        brute = BruteForceIndex(12, metric="cosine")
        brute.add_many(data)
        quantized = QuantizedIndex(12, metric="cosine")
        quantized.add_many(data)
        self.assertGreaterEqual(evaluate_recall(quantized, brute, queries, k=10), 0.75)

    def test_filter_vs_brute_reference_random(self):
        data, queries = make_data(n=150, dim=8, seed=505)
        brute = BruteForceIndex(8, metric="l2")
        brute.add_many(data)
        specs = [
            {"kind": "a"},
            {"price": {"gte": 50, "lt": 120}},
            {"grp": [1, 3]},
            {"kind": "b", "price": (0, 60)},
            [{"kind": "a"}, {"grp": {"ne": 2}}],
        ]
        for spec in specs:
            for q in queries[:3]:
                got = brute.search(q, k=10, filter=spec)
                manual = BruteForceIndex(8, metric="l2")
                manual.add_many([d for d in data if matches_filter(d[2], spec)])
                expected = manual.search(q, k=10)
                self.assertEqual([r.id for r in got], [r.id for r in expected])

    def test_hnsw_filtered_vs_brute_random(self):
        data, queries = make_data(n=150, dim=8, seed=606)
        brute = BruteForceIndex(8, metric="cosine")
        brute.add_many(data)
        hnsw = HNSWIndex(8, metric="cosine", M=8, ef_construction=80, seed=9)
        hnsw.add_many(data)
        spec = {"grp": {"in": [0, 2, 4]}}
        for q in queries[:4]:
            self.assertEqual(
                [r.id for r in hnsw.search(q, k=10, filter=spec)],
                [r.id for r in brute.search(q, k=10, filter=spec)],
            )

    def test_delete_compact_vs_fresh_random(self):
        data, queries = make_data(n=150, dim=8, seed=707)
        index = BruteForceIndex(8, metric="l2")
        index.add_many(data)
        rng = random.Random(1)
        doomed = rng.sample([d[0] for d in data], 40)
        for vid in doomed:
            index.delete(vid)
        index.compact()
        fresh = BruteForceIndex(8, metric="l2")
        fresh.add_many([d for d in data if d[0] not in doomed])
        for q in queries[:5]:
            self.assertEqual(
                [(r.id, r.distance) for r in index.search(q, k=10)],
                [(r.id, r.distance) for r in fresh.search(q, k=10)],
            )

    def test_persistence_vs_original_random(self):
        data, queries = make_data(n=120, dim=8, seed=808)
        index = IVFIndex(8, metric="cosine", nlist=8, nprobe=4, seed=13)
        index.add_many(data)
        with tempfile.TemporaryDirectory() as tmp:
            path = str(Path(tmp) / "ivf.json")
            index.save(path)
            loaded = IVFIndex.load(path)
        for q in queries[:5]:
            self.assertEqual(
                [(r.id, r.distance) for r in index.search(q, k=10)],
                [(r.id, r.distance) for r in loaded.search(q, k=10)],
            )

    def test_recall_at_k_bounds_random(self):
        data, queries = make_data(n=100, dim=8, seed=909)
        brute = BruteForceIndex(8, metric="l2")
        brute.add_many(data)
        hnsw = HNSWIndex(8, metric="l2", M=8, ef_construction=80, seed=4)
        hnsw.add_many(data)
        for q in queries[:5]:
            value = recall_at_k(hnsw.search(q, k=10), brute.search(q, k=10), k=10)
            self.assertGreaterEqual(value, 0.0)
            self.assertLessEqual(value, 1.0)

    def test_batch_search_matches_single_random(self):
        data, queries = make_data(n=100, dim=8, seed=111)
        index = IVFIndex(8, metric="l2", nlist=6, nprobe=6)
        index.add_many(data)
        batched = index.search_many(queries, k=7)
        singles = [index.search(q, k=7) for q in queries]
        for b, s in zip(batched, singles):
            self.assertEqual([r.id for r in b], [r.id for r in s])


if __name__ == "__main__":
    unittest.main()
