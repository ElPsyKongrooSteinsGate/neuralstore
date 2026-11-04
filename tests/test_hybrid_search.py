from __future__ import annotations

import io
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

import main
from main import load_semantic_index, synchronize_semantic_index
from src.analytics.benchmark import benchmark_hybrid_search, benchmark_semantic_search
from src.hybrid_search import HybridSearch
from src.neuralstore import NeuralStore
from src.semantic_index import SemanticIndex


class FixedNeuralSearch:
    records = {"first": {}, "second": {}}

    def search(self, query, top_k):
        return [
            {"id": "first", "record": {"name": "first"}, "score": 0.9},
            {"id": "second", "record": {"name": "second"}, "score": 0.2},
        ][:top_k]


class FixedSemanticSearch:
    records = {"first": {}, "second": {}}

    def search(self, query, top_k):
        return [
            {"id": "second", "record": {"name": "second"}, "score": 0.8},
            {"id": "first", "record": {"name": "first"}, "score": 0.1},
        ][:top_k]


class HybridSearchTests(unittest.TestCase):
    def test_fuses_ranks_without_comparing_engine_scores(self) -> None:
        hybrid = HybridSearch(
            FixedNeuralSearch(),
            FixedSemanticSearch(),
            rrf_constant=0,
            neural_weight=1.0,
            semantic_weight=0.5,
        )
        results = hybrid.search("query", top_k=2)

        self.assertEqual([item["id"] for item in results], ["first", "second"])
        self.assertAlmostEqual(results[0]["score"], 1.0 + 0.5 * 0.5)
        self.assertAlmostEqual(results[1]["score"], 0.5 + 0.5 * 1.0)
        self.assertEqual(results[0]["neural_rank"], 1)
        self.assertEqual(results[0]["semantic_rank"], 2)
        self.assertEqual(results[0]["neural_score"], 0.9)
        self.assertEqual(results[0]["semantic_score"], 0.1)

    def test_empty_indexes_return_no_results(self) -> None:
        store = NeuralStore(seed=7, online_steps=1, replay_batch_size=2)
        semantic = SemanticIndex()
        self.assertEqual(HybridSearch(store, semantic).search("empty"), [])

    def test_rejects_invalid_weights(self) -> None:
        with self.assertRaises(ValueError):
            HybridSearch(FixedNeuralSearch(), FixedSemanticSearch(), neural_weight=0, semantic_weight=0)
        with self.assertRaises(ValueError):
            HybridSearch(FixedNeuralSearch(), FixedSemanticSearch(), rrf_constant=-1)

    def test_semantic_index_reconciles_to_neuralstore_records(self) -> None:
        store = NeuralStore(seed=7, online_steps=1, replay_batch_size=2)
        store.insert_many([("alpha", {"topic": "database"}), ("beta", {"topic": "systems"})])
        semantic = SemanticIndex()
        semantic.insert_many([("alpha", {"topic": "database"}), ("beta", {"topic": "systems"})])

        semantic = synchronize_semantic_index(store, semantic)
        self.assertEqual(list(semantic.records.items()), list(store.records.items()))

        store.update("alpha", {"topic": "updated database"})
        semantic = synchronize_semantic_index(store, semantic)
        self.assertEqual(semantic.records["alpha"], store.records["alpha"])
        self.assertEqual(semantic.keys, ["alpha", "beta"])

        store.delete("beta")
        semantic = synchronize_semantic_index(store, semantic)
        self.assertEqual(list(semantic.records.items()), list(store.records.items()))

    def test_cli_hybrid_search_uses_both_saved_indexes(self) -> None:
        store = NeuralStore(seed=7, online_steps=1, replay_batch_size=2)
        records = [
            ("linus", {"name": "Linus", "focus": "operating systems"}),
            ("ada", {"name": "Ada", "focus": "distributed systems"}),
        ]
        store.insert_many(records)
        semantic = SemanticIndex()
        semantic.insert_many(records)

        with tempfile.TemporaryDirectory() as directory:
            db_path = Path(directory) / "store.pt"
            store.save(str(db_path))
            semantic.save(main.semantic_checkpoint_path(db_path))
            output = io.StringIO()
            with patch.object(
                sys,
                "argv",
                ["main.py", "--db", str(db_path), "hybrid-search", "operating systems", "--top-k", "2"],
            ), redirect_stdout(output):
                exit_code = main.main()

        self.assertEqual(exit_code, 0)
        self.assertIn("fused_score=", output.getvalue())
        self.assertIn("neural_rank=", output.getvalue())
        self.assertIn("semantic_rank=", output.getvalue())

    def test_cli_add_updates_both_checkpoints(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            db_path = Path(directory) / "store.pt"
            initial_store = NeuralStore(seed=7, online_steps=1, replay_batch_size=2)
            initial_store.save(str(db_path))
            SemanticIndex().save(main.semantic_checkpoint_path(db_path))

            with patch.object(
                sys,
                "argv",
                ["main.py", "--db", str(db_path), "add", "item", '{"topic":"databases"}'],
            ), redirect_stdout(io.StringIO()):
                exit_code = main.main()

            loaded_store = NeuralStore.load(str(db_path))
            loaded_semantic = load_semantic_index(db_path, loaded_store)

        self.assertEqual(exit_code, 0)
        self.assertEqual(loaded_semantic.records, loaded_store.records)

    def test_semantic_benchmark_reports_latency_without_mutation(self) -> None:
        semantic = SemanticIndex()
        semantic.insert_many([
            ("alpha", {"topic": "database systems"}),
            ("beta", {"topic": "language models"}),
        ])
        records_before = dict(semantic.records)
        matrix_before = semantic.matrix.clone()

        report = benchmark_semantic_search(
            semantic, iterations=3, queries=["database query"], top_k=1
        )

        self.assertEqual(report["engine"], "semantic")
        self.assertEqual(report["iterations"], 3)
        self.assertEqual(report["records"], 2)
        self.assertGreaterEqual(report["median_ms"], 0)
        self.assertGreaterEqual(report["p95_ms"], report["median_ms"])
        self.assertGreater(report["throughput_per_second"], 0)
        self.assertEqual(semantic.records, records_before)
        self.assertTrue((semantic.matrix == matrix_before).all())

    def test_hybrid_benchmark_reports_latency_without_mutation(self) -> None:
        store = NeuralStore(seed=7, online_steps=1, replay_batch_size=2)
        entries = [
            ("alpha", {"topic": "database systems"}),
            ("beta", {"topic": "language models"}),
        ]
        store.insert_many(entries)
        semantic = SemanticIndex()
        semantic.insert_many(entries)
        store_records = dict(store.records)
        semantic_records = dict(semantic.records)
        semantic_matrix = semantic.matrix.clone()
        training_steps = store.training_steps

        report = benchmark_hybrid_search(
            store,
            semantic,
            iterations=3,
            queries=["database systems"],
            neural_queries=[{"topic": "database systems"}],
            top_k=1,
        )

        self.assertEqual(report["engine"], "hybrid")
        self.assertEqual(report["iterations"], 3)
        self.assertEqual(report["neural_records"], 2)
        self.assertEqual(report["semantic_records"], 2)
        self.assertGreaterEqual(report["median_ms"], 0)
        self.assertGreaterEqual(report["p95_ms"], report["median_ms"])
        self.assertGreater(report["throughput_per_second"], 0)
        self.assertEqual(store.records, store_records)
        self.assertEqual(store.training_steps, training_steps)
        self.assertEqual(semantic.records, semantic_records)
        self.assertTrue((semantic.matrix == semantic_matrix).all())

    def test_benchmark_rejects_invalid_iterations(self) -> None:
        semantic = SemanticIndex()
        with self.assertRaises(ValueError):
            benchmark_semantic_search(semantic, iterations=0)

    def test_cli_semantic_and_hybrid_benchmarks_are_read_only(self) -> None:
        store = NeuralStore(seed=7, online_steps=1, replay_batch_size=2)
        entries = [
            ("alpha", {"topic": "database systems"}),
            ("beta", {"topic": "language models"}),
        ]
        store.insert_many(entries)
        semantic = SemanticIndex()
        semantic.insert_many(entries)

        with tempfile.TemporaryDirectory() as directory:
            db_path = Path(directory) / "bench.pt"
            semantic_path = main.semantic_checkpoint_path(db_path)
            store.save(str(db_path))
            semantic.save(semantic_path)
            store_bytes_before = db_path.read_bytes()
            semantic_bytes_before = semantic_path.read_bytes()

            for mode in ("semantic", "hybrid"):
                output = io.StringIO()
                argv = [
                    "main.py", "--db", str(db_path), "benchmark", "--mode", mode,
                    "--query", "database systems", "--iterations", "2",
                ]
                if mode == "hybrid":
                    argv.extend(["--neural-query", '{"topic":"database systems"}'])
                with patch.object(sys, "argv", argv), redirect_stdout(output):
                    exit_code = main.main()
                self.assertEqual(exit_code, 0)
                self.assertIn("Median latency:", output.getvalue())
                self.assertIn("p95 latency:", output.getvalue())

            self.assertEqual(db_path.read_bytes(), store_bytes_before)
            self.assertEqual(semantic_path.read_bytes(), semantic_bytes_before)


if __name__ == "__main__":
    unittest.main()
