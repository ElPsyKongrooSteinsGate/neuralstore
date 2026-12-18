"""Fuse NeuralStore and SemanticIndex rankings with reciprocal-rank fusion."""

from __future__ import annotations

import math
from typing import Any

from src.neuralstore import NeuralStore
from src.semantic_index import SemanticIndex


class HybridSearch:
    """Search both engines and fuse ranked results using reciprocal-rank fusion.

    Similarity scores from NeuralStore and SemanticIndex are on different scales,
    so this class combines ranks rather than directly adding those scores.
    """

    def __init__(
        self,
        neural_store: NeuralStore,
        semantic_index: SemanticIndex,
        *,
        rrf_constant: int = 60,
        neural_weight: float = 1.0,
        semantic_weight: float = 1.0,
    ) -> None:
        if rrf_constant < 0:
            raise ValueError("rrf_constant must be >= 0")
        if (not math.isfinite(neural_weight) or not math.isfinite(semantic_weight)
                or neural_weight < 0 or semantic_weight < 0):
            raise ValueError("engine weights must be finite and >= 0")
        if neural_weight == 0 and semantic_weight == 0:
            raise ValueError("at least one engine weight must be > 0")
        self.neural_store = neural_store
        self.semantic_index = semantic_index
        self.rrf_constant = rrf_constant
        self.neural_weight = neural_weight
        self.semantic_weight = semantic_weight

    def search(
        self,
        query: Any,
        top_k: int = 5,
        *,
        neural_query: Any | None = None,
        semantic_query: Any | None = None,
    ) -> list[dict[str, Any]]:
        """Return a fused ranking; optional per-engine queries can differ."""
        if top_k < 1:
            raise ValueError("top_k must be >= 1")

        if self.neural_weight:
            neural_results = self.neural_store.search(
                query if neural_query is None else neural_query,
                top_k=max(1, len(self.neural_store.records)),
            )
        else:
            neural_results = []
        if self.semantic_weight:
            semantic_results = self.semantic_index.search(
                query if semantic_query is None else semantic_query,
                top_k=max(1, len(self.semantic_index.records)),
            )
        else:
            semantic_results = []

        fused: dict[str, dict[str, Any]] = {}
        for rank, result in enumerate(neural_results, start=1):
            record_id = result["id"]
            entry = fused.setdefault(record_id, {
                "id": record_id,
                "record": result["record"],
                "score": 0.0,
                "neural_score": None,
                "semantic_score": None,
                "neural_rank": None,
                "semantic_rank": None,
            })
            entry["neural_rank"] = rank
            entry["neural_score"] = result["score"]
            entry["score"] += self.neural_weight / (self.rrf_constant + rank)

        for rank, result in enumerate(semantic_results, start=1):
            record_id = result["id"]
            entry = fused.setdefault(record_id, {
                "id": record_id,
                "record": result["record"],
                "score": 0.0,
                "neural_score": None,
                "semantic_score": None,
                "neural_rank": None,
                "semantic_rank": None,
            })
            # NeuralStore is the primary record source when the same ID exists.
            if entry["neural_rank"] is None:
                entry["record"] = result["record"]
            entry["semantic_rank"] = rank
            entry["semantic_score"] = result["score"]
            entry["score"] += self.semantic_weight / (self.rrf_constant + rank)

        ranked = sorted(fused.values(), key=lambda item: (-item["score"], item["id"]))
        return ranked[:top_k]
