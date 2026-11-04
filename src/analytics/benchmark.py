"""Read-only search latency benchmark for a loaded NeuralStore."""

from __future__ import annotations

import statistics
import time
from typing import Any

from src.hybrid_search import HybridSearch
from src.neuralstore import NeuralStore
from src.semantic_index import SemanticIndex


def _latency_report(
    durations: list[float],
    iterations: int,
    records: int,
    **metadata: Any,
) -> dict[str, Any]:
    if not durations:
        return {
            "iterations": 0,
            "records": records,
            "median_ms": None,
            "p95_ms": None,
            "throughput_per_second": None,
            **metadata,
        }

    ordered = sorted(durations)
    p95_index = max(0, min(len(ordered) - 1, int(0.95 * len(ordered) + 0.999999) - 1))
    total_seconds = sum(durations)
    return {
        "iterations": iterations,
        "records": records,
        "median_ms": statistics.median(durations) * 1000,
        "p95_ms": ordered[p95_index] * 1000,
        "throughput_per_second": iterations / total_seconds if total_seconds else float("inf"),
        **metadata,
    }


def _check_benchmark_inputs(iterations: int, top_k: int, queries: list[Any] | None) -> None:
    if iterations < 1:
        raise ValueError("iterations must be >= 1")
    if top_k < 1:
        raise ValueError("top_k must be >= 1")
    if queries is not None and not queries:
        raise ValueError("at least one query is required")


def benchmark_search(
    store: NeuralStore,
    iterations: int = 100,
    queries: list[Any] | None = None,
) -> dict[str, Any]:
    """Measure search latency without modifying records or model state."""
    if iterations < 1:
        raise ValueError("iterations must be >= 1")
    if not store.records:
        return {
            "iterations": 0,
            "records": 0,
            "median_ms": None,
            "p95_ms": None,
            "throughput_per_second": None,
        }

    if queries is None:
        queries = [next(iter(store.records.values()))]
    if not queries:
        raise ValueError("at least one query is required")

    durations: list[float] = []
    for index in range(iterations):
        query = queries[index % len(queries)]
        start = time.perf_counter()
        store.search(query, top_k=5)
        durations.append(time.perf_counter() - start)

    median_seconds = statistics.median(durations)
    ordered = sorted(durations)
    p95_index = max(0, min(len(ordered) - 1, int(0.95 * len(ordered) + 0.999999) - 1))
    p95_seconds = ordered[p95_index]
    total_seconds = sum(durations)
    return {
        "iterations": iterations,
        "records": len(store.records),
        "median_ms": median_seconds * 1000,
        "p95_ms": p95_seconds * 1000,
        "throughput_per_second": iterations / total_seconds if total_seconds else float("inf"),
    }


def benchmark_semantic_search(
    semantic_index: SemanticIndex,
    iterations: int = 100,
    queries: list[Any] | None = None,
    top_k: int = 5,
) -> dict[str, Any]:
    """Measure semantic query latency, including query embedding, read-only."""
    _check_benchmark_inputs(iterations, top_k, queries)
    if not semantic_index.records:
        return _latency_report([], 0, 0, engine="semantic")

    selected_queries = queries or [next(iter(semantic_index.records.values()))]
    semantic_index.search(selected_queries[0], top_k=top_k)  # warm-up, not timed
    durations: list[float] = []
    for index in range(iterations):
        query = selected_queries[index % len(selected_queries)]
        start = time.perf_counter()
        semantic_index.search(query, top_k=top_k)
        durations.append(time.perf_counter() - start)
    return _latency_report(
        durations,
        iterations,
        len(semantic_index.records),
        engine="semantic",
        top_k=top_k,
    )


def benchmark_hybrid_search(
    neural_store: NeuralStore,
    semantic_index: SemanticIndex,
    iterations: int = 100,
    queries: list[Any] | None = None,
    neural_queries: list[Any] | None = None,
    top_k: int = 5,
    rrf_constant: int = 60,
) -> dict[str, Any]:
    """Measure fused query latency, including both engines and RRF fusion."""
    _check_benchmark_inputs(iterations, top_k, queries)
    if neural_queries is not None and not neural_queries:
        raise ValueError("neural_queries must not be empty")
    if rrf_constant < 0:
        raise ValueError("rrf_constant must be >= 0")

    record_count = max(len(neural_store.records), len(semantic_index.records))
    metadata = {
        "engine": "hybrid",
        "neural_records": len(neural_store.records),
        "semantic_records": len(semantic_index.records),
        "top_k": top_k,
        "rrf_constant": rrf_constant,
    }
    if record_count == 0:
        return _latency_report([], 0, 0, **metadata)

    default_query = (
        next(iter(semantic_index.records.values()))
        if semantic_index.records
        else next(iter(neural_store.records.values()))
    )
    selected_queries = queries or [default_query]
    selected_neural_queries = neural_queries
    hybrid = HybridSearch(neural_store, semantic_index, rrf_constant=rrf_constant)

    first_neural_query = (
        selected_neural_queries[0] if selected_neural_queries is not None else selected_queries[0]
    )
    hybrid.search(
        selected_queries[0],
        top_k=top_k,
        neural_query=first_neural_query,
        semantic_query=selected_queries[0],
    )  # warm-up, not timed

    durations: list[float] = []
    for index in range(iterations):
        query = selected_queries[index % len(selected_queries)]
        neural_query = (
            selected_neural_queries[index % len(selected_neural_queries)]
            if selected_neural_queries is not None
            else query
        )
        start = time.perf_counter()
        hybrid.search(
            query,
            top_k=top_k,
            neural_query=neural_query,
            semantic_query=query,
        )
        durations.append(time.perf_counter() - start)
    return _latency_report(durations, iterations, record_count, **metadata)


def print_search_benchmark(store: NeuralStore, iterations: int = 100) -> None:
    report = benchmark_search(store, iterations=iterations)
    print("Search benchmark (read-only; timings are local and approximate)")
    print(f"Records: {report['records']}")
    if report["iterations"] == 0:
        print("No records available; no searches were run.")
        return
    print(f"Search iterations: {report['iterations']}")
    print(f"Median latency: {report['median_ms']:.3f} ms")
    print(f"p95 latency: {report['p95_ms']:.3f} ms")
    print(f"Throughput: {report['throughput_per_second']:.2f} searches/sec")


def print_semantic_benchmark(
    semantic_index: SemanticIndex,
    iterations: int = 100,
    query: Any | None = None,
    top_k: int = 5,
) -> None:
    report = benchmark_semantic_search(
        semantic_index,
        iterations=iterations,
        queries=[query] if query is not None else None,
        top_k=top_k,
    )
    print_benchmark_report("Semantic search", report)


def print_hybrid_benchmark(
    neural_store: NeuralStore,
    semantic_index: SemanticIndex,
    iterations: int = 100,
    query: Any | None = None,
    neural_query: Any | None = None,
    top_k: int = 5,
    rrf_constant: int = 60,
) -> None:
    report = benchmark_hybrid_search(
        neural_store,
        semantic_index,
        iterations=iterations,
        queries=[query] if query is not None else None,
        neural_queries=[neural_query] if neural_query is not None else None,
        top_k=top_k,
        rrf_constant=rrf_constant,
    )
    print_benchmark_report("Hybrid search", report)


def print_benchmark_report(title: str, report: dict[str, Any]) -> None:
    print(f"{title} benchmark (read-only; local approximate timings)")
    print(f"Records: {report['records']}")
    if report["iterations"] == 0:
        print("No records available; no searches were run.")
        return
    print(f"Search iterations: {report['iterations']}")
    print(f"Top-k: {report['top_k']}")
    if report["engine"] == "hybrid":
        print(
            "Index records (NeuralStore / semantic): "
            f"{report['neural_records']} / {report['semantic_records']}"
        )
        print(f"RRF constant: {report['rrf_constant']}")
    print(f"Median latency: {report['median_ms']:.3f} ms")
    print(f"p95 latency: {report['p95_ms']:.3f} ms")
    print(f"Throughput: {report['throughput_per_second']:.2f} searches/sec")
    print("One warm-up search was excluded from timing; index state is not modified.")
