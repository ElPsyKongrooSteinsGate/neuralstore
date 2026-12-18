"""Command-line interface for NeuralStore."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from src.analytics.benchmark import (
    print_hybrid_benchmark,
    print_search_benchmark,
    print_semantic_benchmark,
)
from src.analytics.importance import print_importance_analytics
from src.analytics.integrity import print_integrity_report
from src.analytics.search import print_search_diagnostics
from src.analytics.stats import print_database_stats
from src.analytics.training import print_training_history
from src.analytics.retrieval import print_retrieval_evaluation
from data.import_json import import_json_file
from src.hybrid_search import HybridSearch
from src.neuralstore import NeuralStore
from src.semantic_index import SemanticIndex


def load_store(path: Path) -> NeuralStore:
    if path.exists():
        return NeuralStore.load(str(path))
    return NeuralStore(seed=7)


def semantic_checkpoint_path(db_path: Path) -> Path:
    """Return the semantic checkpoint paired with a NeuralStore checkpoint."""
    return db_path.with_name(f"{db_path.stem}.semantic{db_path.suffix or '.pt'}")


def synchronize_semantic_index(
    store: NeuralStore,
    semantic: SemanticIndex,
    model_name_or_path: str | None = None,
) -> SemanticIndex:
    """Reconcile semantic entries and embeddings against the authoritative store."""
    expected_records = list(store.records.items())
    if (list(semantic.records.items()) == expected_records
            and (model_name_or_path is None
                 or semantic.model_name_or_path == model_name_or_path)):
        return semantic

    selected_model = model_name_or_path or semantic.model_name_or_path
    if model_name_or_path is not None and semantic.model_name_or_path != model_name_or_path:
        semantic = SemanticIndex(model_name_or_path=selected_model, device=semantic.device)
    elif semantic.keys != [record_id for record_id in store.records if record_id in semantic.records]:
        # Preserve source insertion order if the cache's ordering has drifted.
        semantic = SemanticIndex(model_name_or_path=selected_model, device=semantic.device)

    expected_ids = set(store.records)
    for record_id in list(semantic.keys):
        if record_id not in expected_ids:
            semantic.delete(record_id)

    updates: list[tuple[str, Any]] = []
    additions: list[tuple[str, Any]] = []
    for record_id, record in expected_records:
        if record_id not in semantic.records:
            additions.append((record_id, record))
        elif semantic.records[record_id] != record:
            updates.append((record_id, record))

    for record_id, record in updates:
        semantic.update(record_id, record)
    if additions:
        semantic.insert_many(additions)
    return semantic


def load_semantic_index(
    db_path: Path,
    store: NeuralStore,
    model_name_or_path: str | None = None,
    *,
    persist: bool = True,
) -> SemanticIndex:
    """Load or initialize the paired semantic index, then reconcile its records."""
    checkpoint_path = semantic_checkpoint_path(db_path)
    if checkpoint_path.exists():
        semantic = SemanticIndex.load(checkpoint_path)
    else:
        if model_name_or_path is None:
            bundled_model = (
                Path(__file__).resolve().parent
                / "model"
                / "embedding_model"
                / "all-minilm-l6-v2"
            )
            model_name_or_path = str(bundled_model) if bundled_model.exists() else None
        semantic = SemanticIndex(model_name_or_path=model_name_or_path, seed=7)

    semantic = synchronize_semantic_index(store, semantic, model_name_or_path)
    if persist:
        semantic.save(checkpoint_path)
    return semantic


def save_indexes(store: NeuralStore, semantic: SemanticIndex, db_path: Path) -> None:
    """Persist both indexes; NeuralStore remains the source of truth on reload."""
    semantic.save(semantic_checkpoint_path(db_path))
    store.save(str(db_path))


def parse_record(raw: str) -> Any:
    try:
        return json.loads(raw)
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid JSON: {exc.msg} (column {exc.colno})") from exc


def parse_query_or_text(raw: str) -> Any:
    """Treat valid JSON query text as structured input, otherwise keep it as text."""
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        return raw


def print_matches(matches: list[dict[str, Any]]) -> None:
    if not matches:
        print("No matching records.")
        return
    for match in matches:
        print(
            f"{match['id']}  score={match['score']:.4f}  "
            f"importance={match['importance']:.4f}  "
            f"record={json.dumps(match['record'], ensure_ascii=False)}"
        )


def print_semantic_matches(matches: list[dict[str, Any]]) -> None:
    if not matches:
        print("No semantic matches.")
        return
    for match in matches:
        print(
            f"{match['id']}  semantic_score={match['score']:.4f}  "
            f"record={json.dumps(match['record'], ensure_ascii=False)}"
        )


def print_hybrid_matches(matches: list[dict[str, Any]]) -> None:
    if not matches:
        print("No hybrid matches.")
        return
    for match in matches:
        print(
            f"{match['id']}  fused_score={match['score']:.6f}  "
            f"neural_rank={match['neural_rank']}  "
            f"semantic_rank={match['semantic_rank']}  "
            f"record={json.dumps(match['record'], ensure_ascii=False)}"
        )


def run_interactive(
    store: NeuralStore, semantic: SemanticIndex, db_path: Path
) -> None:
    print(f"NeuralStore CLI — database: {db_path}")
    print("Commands: add, import-json, read, update, delete, search, semantic-search, hybrid-search, benchmark, stats, analytics, list, quit")
    print('Enter records and search queries as JSON, e.g. {"name": "Ada"}.')
    while True:
        try:
            command = input("\nneuralstore> ").strip().lower()
            if command in {"quit", "exit", "q"}:
                break
            if command in {"list", "ls"}:
                for item in store.all_records():
                    print(f"{item['id']}: {json.dumps(item['record'], ensure_ascii=False)}")
                if not store.records:
                    print("No records stored.")
            elif command in {"add", "insert"}:
                store.insert(input("Record ID: ").strip(), parse_record(input("Record JSON: ")))
                semantic = synchronize_semantic_index(store, semantic)
                save_indexes(store, semantic, db_path)
                print("Record added and saved.")
            elif command == "import-json":
                path = input("JSON file path: ").strip().strip('"')
                imported = import_json_file(store, path)
                semantic = synchronize_semantic_index(store, semantic)
                save_indexes(store, semantic, db_path)
                print(f"Imported {imported} record(s) and saved.")
            elif command == "update":
                record_id = input("Record ID: ").strip()
                store.update(record_id, parse_record(input("Replacement record JSON: ")))
                semantic = synchronize_semantic_index(store, semantic)
                save_indexes(store, semantic, db_path)
                print("Record updated and saved.")
            elif command == "read":
                print(json.dumps(store.read(input("Record ID: ").strip()), ensure_ascii=False, indent=2))
            elif command == "delete":
                store.delete(input("Record ID: ").strip())
                semantic = synchronize_semantic_index(store, semantic)
                save_indexes(store, semantic, db_path)
                print("Record deleted and saved.")
            elif command == "search":
                query = parse_record(input("Query JSON: "))
                raw_top_k = input("Number of results [5]: ").strip()
                print_matches(store.search(query, top_k=int(raw_top_k) if raw_top_k else 5))
            elif command in {"semantic-search", "semantic"}:
                query = input("Text query: ").strip()
                raw_top_k = input("Number of results [5]: ").strip()
                results = semantic.search(query, top_k=int(raw_top_k) if raw_top_k else 5)
                print_semantic_matches(results)
            elif command in {"hybrid-search", "hybrid"}:
                query = input("Search query (text or JSON): ").strip()
                raw_top_k = input("Number of results [5]: ").strip()
                parsed_query = parse_query_or_text(query)
                results = HybridSearch(store, semantic).search(
                    parsed_query,
                    top_k=int(raw_top_k) if raw_top_k else 5,
                    semantic_query=query,
                )
                print_hybrid_matches(results)
            elif command == "stats":
                print_database_stats(store, db_path)
            elif command == "benchmark":
                mode = input("Benchmark type [neural/semantic/hybrid] (neural): ").strip().lower()
                raw_iterations = input("Search iterations [100]: ").strip()
                iterations = int(raw_iterations) if raw_iterations else 100
                if mode in {"", "neural"}:
                    print_search_benchmark(store, iterations)
                else:
                    query_text = input("Query (optional): ").strip()
                    query = parse_query_or_text(query_text) if query_text else None
                    if mode == "semantic":
                        print_semantic_benchmark(semantic, iterations, query=query)
                    elif mode == "hybrid":
                        print_hybrid_benchmark(
                            store,
                            semantic,
                            iterations,
                            query=query,
                            neural_query=query if isinstance(query, dict) else None,
                        )
                    else:
                        print("Benchmark type must be neural, semantic, or hybrid.")
            elif command in {"analytics importance", "importance"}:
                print_importance_analytics(store)
            elif command in {"analytics integrity", "integrity"}:
                print_integrity_report(store)
            elif command in {"analytics search", "search-diagnostics"}:
                query = parse_record(input("Query JSON: "))
                raw_top_k = input("Number of results [5]: ").strip()
                print_search_diagnostics(store, query, top_k=int(raw_top_k) if raw_top_k else 5)
            elif command in {"analytics training", "training-history"}:
                raw_last = input("Recent training steps [100]: ").strip()
                print_training_history(store, last=int(raw_last) if raw_last else 100)
            elif command in {"analytics evaluate", "evaluate"}:
                path = input("Labeled evaluation JSON path: ").strip().strip('"')
                raw_top_k = input("Top-k [5]: ").strip()
                print_retrieval_evaluation(
                    store, path, top_k=int(raw_top_k) if raw_top_k else 5
                )
            elif command in {"help", "?"}:
                print("Commands: add, import-json, read, update, delete, search, semantic-search, hybrid-search, benchmark, stats, analytics, list, quit")
            elif command:
                print(f"Unknown command: {command}. Type 'help' for commands.")
        except (ValueError, KeyError, OSError) as exc:
            print(f"Error: {exc}")
        except (EOFError, KeyboardInterrupt):
            print()
            break


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Store and search JSON records using NeuralStore.")
    parser.add_argument("--db", type=Path, default=Path("neuralstore.pt"),
                        help="checkpoint file to read/write (default: neuralstore.pt)")
    subparsers = parser.add_subparsers(dest="command")
    add_parser = subparsers.add_parser("add", help="insert a JSON record")
    add_parser.add_argument("record_id")
    add_parser.add_argument("json_record", help="record as a JSON string")
    import_parser = subparsers.add_parser("import-json", help="insert records from a JSON file")
    import_parser.add_argument("json_file", type=Path, help="path to the JSON file")
    read_parser = subparsers.add_parser("read", help="read a record by ID")
    read_parser.add_argument("record_id")
    update_parser = subparsers.add_parser("update", help="replace a JSON record")
    update_parser.add_argument("record_id")
    update_parser.add_argument("json_record", help="replacement record as JSON")
    delete_parser = subparsers.add_parser("delete", help="delete a record by ID")
    delete_parser.add_argument("record_id")
    search_parser = subparsers.add_parser("search", help="search by JSON query")
    search_parser.add_argument("json_query", help="query as a JSON string")
    search_parser.add_argument("--top-k", type=int, default=5)
    search_parser.add_argument("--latent-weight", type=float, default=0.8)
    semantic_parser = subparsers.add_parser(
        "semantic-search", help="search records using semantic text embeddings"
    )
    semantic_parser.add_argument("query", help="natural-language search query")
    semantic_parser.add_argument("--top-k", type=int, default=5)
    hybrid_parser = subparsers.add_parser(
        "hybrid-search", help="fuse NeuralStore and semantic rankings"
    )
    hybrid_parser.add_argument("query", help="natural-language query or JSON query")
    hybrid_parser.add_argument(
        "--neural-query",
        help="optional JSON query for NeuralStore (defaults to parsed query)",
    )
    hybrid_parser.add_argument("--top-k", type=int, default=5)
    hybrid_parser.add_argument("--rrf-constant", type=int, default=60)
    benchmark_parser = subparsers.add_parser(
        "benchmark", help="benchmark neural, semantic, or hybrid search latency"
    )
    benchmark_parser.add_argument("--iterations", type=int, default=100)
    benchmark_parser.add_argument(
        "--mode", choices=("neural", "semantic", "hybrid"), default="neural",
        help="search path to benchmark (default: neural)",
    )
    benchmark_parser.add_argument(
        "--query", help="optional semantic text or JSON query for the benchmark"
    )
    benchmark_parser.add_argument(
        "--neural-query", help="optional JSON query used by the NeuralStore leg of hybrid mode"
    )
    benchmark_parser.add_argument("--top-k", type=int, default=5)
    benchmark_parser.add_argument("--rrf-constant", type=int, default=60)
    subparsers.add_parser("stats", help="show database and model statistics")
    analytics_parser = subparsers.add_parser("analytics", help="show analytics reports")
    analytics_subparsers = analytics_parser.add_subparsers(dest="analytics_command", required=True)
    analytics_subparsers.add_parser("importance", help="summarize record importance scores")
    analytics_subparsers.add_parser("integrity", help="check internal store consistency")
    search_analytics_parser = analytics_subparsers.add_parser(
        "search", help="diagnose search scores and ranking changes"
    )
    search_analytics_parser.add_argument("json_query", help="query as a JSON string")
    search_analytics_parser.add_argument("--top-k", type=int, default=5)
    training_parser = analytics_subparsers.add_parser(
        "training", help="summarize recent combined training losses"
    )
    training_parser.add_argument("--last", type=int, default=100,
                                 help="number of recent training steps to summarize")
    evaluate_parser = analytics_subparsers.add_parser(
        "evaluate", help="evaluate retrieval against labeled queries in a JSON file"
    )
    evaluate_parser.add_argument("json_file", type=Path, help="labeled query JSON file")
    evaluate_parser.add_argument("--top-k", type=int, default=5)
    subparsers.add_parser("list", help="list all records")
    subparsers.add_parser("repl", help="start the interactive prompt")
    return parser


def main() -> int:
    args = build_parser().parse_args()
    db_path: Path = args.db
    try:
        store = load_store(db_path)
        needs_semantic_index = args.command in {
            None, "repl", "add", "import-json", "update", "delete",
            "semantic-search", "hybrid-search",
        } or (args.command == "benchmark" and args.mode != "neural")
        semantic = (
            load_semantic_index(
                db_path,
                store,
                persist=not (args.command == "benchmark"),
            )
            if needs_semantic_index
            else None
        )
        if args.command in {None, "repl"}:
            assert semantic is not None
            run_interactive(store, semantic, db_path)
        elif args.command == "add":
            store.insert(args.record_id, parse_record(args.json_record))
            assert semantic is not None
            semantic = synchronize_semantic_index(store, semantic)
            save_indexes(store, semantic, db_path)
            print(f"Added {args.record_id!r} to {db_path} and its semantic index.")
        elif args.command == "import-json":
            imported = import_json_file(store, args.json_file)
            assert semantic is not None
            semantic = synchronize_semantic_index(store, semantic)
            save_indexes(store, semantic, db_path)
            print(f"Imported {imported} record(s) from {args.json_file} into both indexes.")
        elif args.command == "read":
            print(json.dumps(store.read(args.record_id), ensure_ascii=False, indent=2))
        elif args.command == "update":
            store.update(args.record_id, parse_record(args.json_record))
            assert semantic is not None
            semantic = synchronize_semantic_index(store, semantic)
            save_indexes(store, semantic, db_path)
            print(f"Updated {args.record_id!r} in both indexes.")
        elif args.command == "delete":
            store.delete(args.record_id)
            assert semantic is not None
            semantic = synchronize_semantic_index(store, semantic)
            save_indexes(store, semantic, db_path)
            print(f"Deleted {args.record_id!r} from both indexes.")
        elif args.command == "search":
            print_matches(store.search(parse_record(args.json_query), top_k=args.top_k,
                                       latent_weight=args.latent_weight))
        elif args.command == "semantic-search":
            assert semantic is not None
            print_semantic_matches(semantic.search(args.query, top_k=args.top_k))
        elif args.command == "hybrid-search":
            assert semantic is not None
            neural_query = (
                parse_record(args.neural_query)
                if args.neural_query is not None
                else parse_query_or_text(args.query)
            )
            hybrid = HybridSearch(
                store,
                semantic,
                rrf_constant=args.rrf_constant,
            )
            print_hybrid_matches(
                hybrid.search(
                    args.query,
                    top_k=args.top_k,
                    neural_query=neural_query,
                    semantic_query=args.query,
                )
            )
        elif args.command == "stats":
            print_database_stats(store, db_path)
        elif args.command == "benchmark":
            if args.iterations < 1:
                raise ValueError("iterations must be >= 1")
            if args.top_k < 1:
                raise ValueError("top_k must be >= 1")
            if args.rrf_constant < 0:
                raise ValueError("rrf_constant must be >= 0")
            if args.mode == "neural":
                print_search_benchmark(store, iterations=args.iterations)
            elif args.mode == "semantic":
                assert semantic is not None
                print_semantic_benchmark(
                    semantic,
                    iterations=args.iterations,
                    query=args.query,
                    top_k=args.top_k,
                )
            else:
                assert semantic is not None
                neural_query = (
                    parse_record(args.neural_query)
                    if args.neural_query is not None
                    else parse_query_or_text(args.query) if args.query is not None
                    else None
                )
                print_hybrid_benchmark(
                    store,
                    semantic,
                    iterations=args.iterations,
                    query=args.query,
                    neural_query=neural_query,
                    top_k=args.top_k,
                    rrf_constant=args.rrf_constant,
                )
        elif args.command == "analytics" and args.analytics_command == "importance":
            print_importance_analytics(store)
        elif args.command == "analytics" and args.analytics_command == "integrity":
            print_integrity_report(store)
        elif args.command == "analytics" and args.analytics_command == "search":
            print_search_diagnostics(
                store,
                parse_record(args.json_query),
                top_k=args.top_k,
            )
        elif args.command == "analytics" and args.analytics_command == "training":
            print_training_history(store, last=args.last)
        elif args.command == "analytics" and args.analytics_command == "evaluate":
            print_retrieval_evaluation(store, args.json_file, top_k=args.top_k)
        elif args.command == "list":
            for item in store.all_records():
                print(f"{item['id']}: {json.dumps(item['record'], ensure_ascii=False)}")
            if not store.records:
                print("No records stored.")
    except (ValueError, KeyError, OSError, RuntimeError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
