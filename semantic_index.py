from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Any, Iterable, Optional

import torch

try:
    from transformers import AutoModel, AutoTokenizer
except Exception:  # pragma: no cover - optional dependency
    AutoModel = None
    AutoTokenizer = None


class SemanticIndex:
    """Semantic text index backed by a local Hugging Face embedding model.

    The implementation gracefully falls back to a deterministic hash-based
    embedding when the optional transformers dependency is unavailable or the
    local model assets cannot be loaded. This keeps the project functional in
    lightweight environments while still supporting rich local model usage.
    """

    VERSION = 1

    def __init__(
        self,
        model_name_or_path: Optional[str] = None,
        seed: int = 7,
        device: Optional[str] = None,
    ):
        self.model_name_or_path = model_name_or_path
        self.seed = seed
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.records: dict[str, Any] = {}
        self._keys: list[str] = []
        self.matrix = torch.empty((0, 384), dtype=torch.float32)
        self.embedding_dim = 384
        self.model = None
        self.tokenizer = None
        self._use_transformers = False
        if self.model_name_or_path:
            self._load_model()

    def _load_model(self) -> None:
        if not self.model_name_or_path:
            return
        if AutoModel is None or AutoTokenizer is None:
            return

        model_path = Path(self.model_name_or_path)
        if not model_path.exists():
            self.model_name_or_path = str(
                Path(__file__).resolve().parent
                / "model"
                / "embedding_model"
                / "all-minilm-l6-v2"
            )
            model_path = Path(self.model_name_or_path)
            if not model_path.exists():
                return

        try:
            self.tokenizer = AutoTokenizer.from_pretrained(str(model_path))
            self.model = AutoModel.from_pretrained(str(model_path))
            self.model.to(self.device)
            self.model.eval()
            self.embedding_dim = getattr(self.model.config, "hidden_size", 384)
            self.matrix = torch.empty((0, self.embedding_dim), dtype=torch.float32)
            self._use_transformers = True
        except Exception:
            self.model = None
            self.tokenizer = None
            self._use_transformers = False

    def load_model(self, model_name_or_path: Optional[str] = None) -> None:
        self.model_name_or_path = model_name_or_path or self.model_name_or_path
        self._load_model()

    @staticmethod
    def _textify(value: Any) -> str:
        if value is None:
            return ""
        if isinstance(value, str):
            return value
        if isinstance(value, bool):
            return "true" if value else "false"
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            return str(value)
        if isinstance(value, dict):
            chunks: list[str] = []
            for key in sorted(value, key=str):
                nested = SemanticIndex._textify(value[key])
                if nested:
                    chunks.append(f"{key}: {nested}")
            return " ".join(chunks)
        if isinstance(value, (list, tuple)):
            chunks = [SemanticIndex._textify(item) for item in value]
            return " ".join(part for part in chunks if part)
        return str(value)

    def record_to_text(self, record: Any) -> str:
        text = self._textify(record)
        return re.sub(r"\s+", " ", text).strip()

    def _hash_embed(self, text: str) -> torch.Tensor:
        normalized = re.sub(r"\W+", " ", text.lower()).strip()
        if not normalized:
            normalized = "empty"
        tokens = normalized.split()
        vector = torch.zeros(self.embedding_dim, dtype=torch.float32)
        for token in tokens:
            digest = hashlib.blake2b(token.encode("utf-8"), digest_size=16).digest()
            value = int.from_bytes(digest, byteorder="little", signed=False)
            index = value % self.embedding_dim
            contribution = ((value >> 8) % 1000) / 1000.0 + 0.5
            vector[index] += contribution
        norm = torch.linalg.norm(vector)
        if norm > 0:
            vector = vector / norm
        return vector

    def _embed_texts(self, texts: list[str]) -> torch.Tensor:
        if self._use_transformers and self.model is not None and self.tokenizer is not None:
            encoded = self.tokenizer(
                texts,
                padding=True,
                truncation=True,
                max_length=512,
                return_tensors="pt",
            ).to(self.device)
            with torch.no_grad():
                outputs = self.model(**encoded)
                last_hidden = outputs.last_hidden_state
                attention_mask = encoded["attention_mask"].unsqueeze(-1)
                pooled = (last_hidden * attention_mask).sum(dim=1)
                counts = attention_mask.sum(dim=1).clamp_min(1)
                embeddings = pooled / counts
                norms = torch.linalg.norm(embeddings, dim=-1, keepdim=True).clamp_min(1e-12)
                embeddings = embeddings / norms
            return embeddings.cpu()

        return torch.stack([self._hash_embed(text) for text in texts], dim=0).cpu()

    def insert(self, record_id: str, record: Any) -> None:
        if not isinstance(record_id, str) or not record_id:
            raise ValueError("record_id must be a non-empty string")
        if record_id in self.records:
            raise KeyError(f"Record already exists: {record_id}")
        self.records[record_id] = record
        self._keys.append(record_id)
        text = self.record_to_text(record)
        embedding = self._embed_texts([text])[0]
        if self.matrix.numel() == 0:
            self.matrix = embedding.unsqueeze(0)
        else:
            self.matrix = torch.cat([self.matrix, embedding.unsqueeze(0)], dim=0)

    def insert_many(self, records: Iterable[tuple[str, Any]]) -> int:
        prepared = list(records)
        if not prepared:
            return 0

        seen: set[str] = set()
        for record_id, _ in prepared:
            if not isinstance(record_id, str) or not record_id:
                raise ValueError("record_id must be a non-empty string")
            if record_id in seen or record_id in self.records:
                raise KeyError(f"Record already exists: {record_id}")
            seen.add(record_id)

        for record_id, record in prepared:
            self.insert(record_id, record)
        return len(prepared)

    def delete(self, record_id: str) -> None:
        if record_id not in self.records:
            raise KeyError(record_id)
        del self.records[record_id]
        index = self._keys.index(record_id)
        del self._keys[index]
        self.matrix = torch.cat(
            [
                self.matrix[:index],
                self.matrix[index + 1 :],
            ],
            dim=0,
        )

    @property
    def keys(self) -> list[str]:
        return list(self._keys)

    def all_records(self) -> list[dict[str, Any]]:
        return [{"id": rid, "record": self.records[rid]} for rid in self._keys]

    @torch.no_grad()
    def search(self, query: Any, top_k: int = 5) -> list[dict[str, Any]]:
        if top_k < 1:
            raise ValueError("top_k must be >= 1")
        if not self.records:
            return []

        query_text = query if isinstance(query, str) else self.record_to_text(query)
        query_vector = self._embed_texts([query_text])[0]
        if self.matrix.numel() == 0:
            return []

        similarities = self.matrix @ query_vector
        ranked = torch.argsort(similarities, descending=True, stable=True)[:top_k]
        results: list[dict[str, Any]] = []
        for index in ranked.tolist():
            rid = self._keys[index]
            results.append(
                {
                    "id": rid,
                    "record": self.records[rid],
                    "score": float(similarities[index].item()),
                }
            )
        return results

    def save(self, path: str | Path) -> None:
        checkpoint = {
            "version": self.VERSION,
            "records": self.records,
            "keys": self._keys,
            "matrix": self.matrix.cpu(),
            "model_name_or_path": self.model_name_or_path,
            "embedding_dim": self.embedding_dim,
        }
        torch.save(checkpoint, str(path))

    @classmethod
    def load(cls, path: str | Path) -> "SemanticIndex":
        checkpoint = torch.load(str(path), map_location="cpu", weights_only=False)
        if checkpoint.get("version") != cls.VERSION:
            raise ValueError("Unsupported semantic checkpoint version")

        index = cls(model_name_or_path=None)
        index.records = checkpoint.get("records", {})
        index._keys = checkpoint.get("keys", list(index.records))
        matrix = checkpoint.get("matrix")
        if matrix is not None:
            index.matrix = matrix.float()
        else:
            index.matrix = torch.empty((0, index.embedding_dim), dtype=torch.float32)
        if index.matrix.shape[0] == 0 and index.records:
            texts = [index.record_to_text(index.records[rid]) for rid in index._keys]
            index.matrix = index._embed_texts(texts)
        return index

    def __len__(self) -> int:
        return len(self.records)

    def __contains__(self, record_id: str) -> bool:
        return record_id in self.records

    def __iter__(self):
        return iter(self._keys)
