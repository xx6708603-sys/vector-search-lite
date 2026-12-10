"""Benchmark: build time, query latency, recall@10, quantization error.

Run from the repository root:

    PYTHONPATH=src python3 benchmarks/bench.py

Data is synthetic Gaussian vectors (seed 1234). Latencies are wall
clock on the local machine: mean and p95 over 50 queries per cell.
Recall is measured against the exact brute-force index on the same
data. Numbers vary by machine; the README records one measured run
with its sizes/dims/seed labelled.
"""

import random
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from vector_search_lite import (
    BruteForceIndex,
    HNSWIndex,
    IVFIndex,
    QuantizedIndex,
    evaluate_recall,
)

SEED = 1234
K = 10
QUERIES = 50
SIZES = [(200, 8), (500, 16), (1000, 32)]


def make_data(n, dim, rng):
    data = [(f"v{i}", [rng.gauss(0, 1) for _ in range(dim)]) for i in range(n)]
    queries = [[rng.gauss(0, 1) for _ in range(dim)] for _ in range(QUERIES)]
    return data, queries


def time_build(build_fn):
    start = time.perf_counter()
    index = build_fn()
    return index, time.perf_counter() - start


def latency_ms(index, queries, **search_kwargs):
    samples = []
    for q in queries:
        start = time.perf_counter()
        index.search(q, k=K, **search_kwargs)
        samples.append((time.perf_counter() - start) * 1000.0)
    samples.sort()
    mean = statistics.mean(samples)
    p95 = samples[min(len(samples) - 1, int(0.95 * len(samples)))]
    return mean, p95


def main():
    print(f"vector-search-lite benchmark (seed={SEED}, k={K}, queries={QUERIES}, metric=cosine)")
    print("data: synthetic Gaussian vectors; latency = wall clock, local machine")
    print()
    header = (
        f"{'n':>6} {'dim':>4} {'index':>10} {'build_s':>8} "
        f"{'mean_ms':>9} {'p95_ms':>9} {'recall@10':>10}"
    )
    print(header)
    print("-" * len(header))

    for n, dim in SIZES:
        rng = random.Random(SEED)
        data, queries = make_data(n, dim, rng)

        brute, t = time_build(lambda: _build(BruteForceIndex(dim, metric="cosine"), data))
        mean, p95 = latency_ms(brute, queries)
        print(f"{n:>6} {dim:>4} {'brute':>10} {t:>8.3f} {mean:>9.3f} {p95:>9.3f} {'1.0000':>10}")

        hnsw, t = time_build(
            lambda: _build(HNSWIndex(dim, metric="cosine", M=16, ef_construction=200, ef_search=50, seed=42), data)
        )
        mean, p95 = latency_ms(hnsw, queries)
        recall = evaluate_recall(hnsw, brute, queries, k=K)
        print(f"{n:>6} {dim:>4} {'hnsw':>10} {t:>8.3f} {mean:>9.3f} {p95:>9.3f} {recall:>10.4f}")

        nlist = max(4, int(n ** 0.5))
        nprobe = max(1, nlist // 4)
        ivf, t = time_build(
            lambda: _build_ivf(IVFIndex(dim, metric="cosine", nlist=nlist, nprobe=nprobe, seed=42), data)
        )
        mean, p95 = latency_ms(ivf, queries)
        recall = evaluate_recall(ivf, brute, queries, k=K)
        label = f"ivf p{nprobe}/{nlist}"
        print(f"{n:>6} {dim:>4} {label:>10} {t:>8.3f} {mean:>9.3f} {p95:>9.3f} {recall:>10.4f}")

        quant, t = time_build(lambda: _build(QuantizedIndex(dim, metric="cosine"), data))
        mean, p95 = latency_ms(quant, queries)
        recall = evaluate_recall(quant, brute, queries, k=K)
        print(f"{n:>6} {dim:>4} {'int8':>10} {t:>8.3f} {mean:>9.3f} {p95:>9.3f} {recall:>10.4f}")
        print()

    # Quantization error detail on the largest cell.
    rng = random.Random(SEED)
    data, queries = make_data(1000, 32, rng)
    quant = QuantizedIndex(32, metric="cosine")
    quant.add_many(data)
    report = quant.error_report([v for _, v in data])
    dist_errors = [quant.distance_error(q, v) for q in queries[:10] for _, v in data[:50]]
    print("quantization error (n=1000, dim=32, cosine):")
    print(f"  mean_abs_component_error: {report['mean_abs_error']:.6f}")
    print(f"  max_abs_component_error:  {report['max_abs_error']:.6f}")
    print(f"  mean_distance_error:      {statistics.mean(dist_errors):.6f}")
    print(f"  max_distance_error:       {max(dist_errors):.6f}")
    stats = quant.stats()
    print(f"  memory estimate int8:     {stats.memory_estimate_bytes} bytes")
    print(f"  memory estimate float64:  {stats.extra['float64_equivalent_bytes']} bytes")


def _build(index, data):
    index.add_many(data)
    return index


def _build_ivf(index, data):
    index.add_many(data)
    index.train()
    return index


if __name__ == "__main__":
    main()
