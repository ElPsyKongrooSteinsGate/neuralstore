"""Run the same JSON records through NeuralStore and SemanticIndex."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.neuralstore import NeuralStore
from src.hybrid_search import HybridSearch
from src.semantic_index import SemanticIndex


SAMPLE_RECORDS: list[tuple[str, dict[str, Any]]] = [
    (
        "ada",
        {
            "name": "Ada",
            "role": "engineer",
            "focus": "distributed systems and reliable databases",
        },
    ),
    (
        "linus",
        {
            "name": "Linus",
            "role": "maintainer",
            "focus": "operating systems and open source software",
        },
    ),
    (
        "tariq",
        {
            "name": "Tariq",
            "role": "scientist",
            "focus": "machine learning and language models",
        },
    ),
]


def print_results(title: str, results: list[dict[str, Any]]) -> None:
    print(f"\n{title}")
    if not results:
        print("  No matches.")
        return
    for result in results:
        print(f"  {result['id']}  score={result['score']:.4f}")
        print(f"    {result['record']}")


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Compare structured NeuralStore search with semantic text search."
    )
    parser.add_argument(
        "--query",
        default="Who works on distributed systems?",
        help="Natural-language query for SemanticIndex.",
    )
    parser.add_argument(
        "--top-k", type=int, default=3, help="Number of results to show from each index."
    )
    parser.add_argument(
        "--hash-only",
        action="store_true",
        help="Use the deterministic fallback embeddings instead of loading MiniLM.",
    )
    parser.add_argument(
        "--save",
        action="store_true",
        help="Save separate checkpoints in the current directory.",
    )
    args = parser.parse_args()
    if args.top_k < 1:
        parser.error("--top-k must be at least 1")

    local_model = PROJECT_ROOT / "model" / "embedding_model" / "all-minilm-l6-v2"
    model_path = None if args.hash_only else str(local_model)

    neural = NeuralStore(seed=7, online_steps=1, replay_batch_size=4)
    semantic = SemanticIndex(model_name_or_path=model_path, seed=7)

    neural.insert_many(SAMPLE_RECORDS)
    semantic.insert_many(SAMPLE_RECORDS)

    print(f"Semantic embedding mode: {'MiniLM transformer' if semantic.uses_transformer else 'hash fallback'}")
    print_results(
        "NeuralStore — JSON-shaped query",
        neural.search({"focus": "distributed systems"}, top_k=args.top_k),
    )
    print_results(
        f"SemanticIndex — natural-language query: {args.query!r}",
        semantic.search(args.query, top_k=args.top_k),
    )
    hybrid_results = HybridSearch(neural, semantic).search(
        args.query,
        top_k=args.top_k,
        neural_query={"focus": "distributed systems"},
        semantic_query=args.query,
    )
    print(f"\nHybridSearch — reciprocal-rank fusion for: {args.query!r}")
    for result in hybrid_results:
        print(
            f"  {result['id']}  fused={result['score']:.6f}  "
            f"neural_rank={result['neural_rank']}  "
            f"semantic_rank={result['semantic_rank']}"
        )
        print(f"    {result['record']}")

    if args.save:
        neural.save("neuralstore.sample.pt")
        semantic.save("neuralstore.semantic.sample.pt")
        print("\nSaved neuralstore.sample.pt and neuralstore.semantic.sample.pt")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
