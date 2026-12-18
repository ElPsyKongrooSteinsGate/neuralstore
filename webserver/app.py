"""FastAPI application exposing NeuralStore CRUD and search operations."""

from __future__ import annotations

import json
import os
import threading
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, Query, status
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from src.hybrid_search import HybridSearch
from src.neuralstore import NeuralStore
from src.semantic_index import SemanticIndex


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DB_PATH = Path(os.getenv("NEURALSTORE_DB", PROJECT_ROOT / "neuralstore.pt"))
SEMANTIC_MODEL_PATH = os.getenv("NEURALSTORE_MODEL")

store = NeuralStore(seed=7)
semantic = SemanticIndex(model_name_or_path=SEMANTIC_MODEL_PATH, seed=7)
state_lock = threading.RLock()


def _semantic_checkpoint_path(db_path: Path) -> Path:
    return db_path.with_name(f"{db_path.stem}.semantic{db_path.suffix or '.pt'}")


def _load_indexes() -> None:
    global store, semantic

    if DB_PATH.exists():
        store = NeuralStore.load(str(DB_PATH))
    else:
        store = NeuralStore(seed=7)

    if SEMANTIC_MODEL_PATH:
        model_path = SEMANTIC_MODEL_PATH
    else:
        bundled_model = PROJECT_ROOT / "model" / "embedding_model" / "all-minilm-l6-v2"
        model_path = str(bundled_model) if bundled_model.exists() else None

    semantic_path = _semantic_checkpoint_path(DB_PATH)
    if semantic_path.exists():
        semantic = SemanticIndex.load(semantic_path)
    else:
        semantic = SemanticIndex(model_name_or_path=model_path, seed=7)

    _synchronize_semantic()


def _synchronize_semantic() -> None:
    """Keep the semantic index aligned with NeuralStore as the source of truth."""
    expected = list(store.records.items())

    for record_id in list(semantic.keys):
        if record_id not in store.records:
            semantic.delete(record_id)

    additions: list[tuple[str, Any]] = []
    for record_id, record in expected:
        if record_id not in semantic.records:
            additions.append((record_id, record))
        elif semantic.records[record_id] != record:
            semantic.update(record_id, record)

    if additions:
        semantic.insert_many(additions)


def _save_indexes() -> None:
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    semantic.save(_semantic_checkpoint_path(DB_PATH))
    store.save(str(DB_PATH))


def _validate_record(record: Any) -> None:
    try:
        json.dumps(record, allow_nan=False)
    except (TypeError, ValueError) as exc:
        raise HTTPException(status_code=422, detail=f"Record must be JSON-compatible: {exc}")


class RecordRequest(BaseModel):
    id: str = Field(min_length=1)
    record: Any


class RecordReplaceRequest(BaseModel):
    record: Any


class BulkRecordRequest(BaseModel):
    records: list[tuple[str, Any]]


class NeuralSearchRequest(BaseModel):
    query: Any
    top_k: int = Field(default=5, ge=1, le=100)
    latent_weight: float = Field(default=0.8, ge=0.0, le=1.0)


class SemanticSearchRequest(BaseModel):
    query: str
    top_k: int = Field(default=5, ge=1, le=100)


class HybridSearchRequest(BaseModel):
    query: Any
    top_k: int = Field(default=5, ge=1, le=100)
    neural_query: Any | None = None
    semantic_query: str | None = None
    rrf_constant: int = Field(default=60, ge=0)
    neural_weight: float = Field(default=1.0, ge=0.0)
    semantic_weight: float = Field(default=1.0, ge=0.0)


app = FastAPI(
    title="NeuralStore API",
    description="HTTP API for exact records, neural search, semantic search, and hybrid search.",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[origin.strip() for origin in os.getenv("NEURALSTORE_CORS_ORIGINS", "*").split(",") if origin.strip()],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.on_event("startup")
async def startup() -> None:
    with state_lock:
        _load_indexes()


@app.get("/health")
def health() -> dict[str, Any]:
    with state_lock:
        return {
            "status": "ok",
            "record_count": len(store.records),
            "db_path": str(DB_PATH),
            "semantic_transformer_enabled": semantic.uses_transformer,
        }


@app.get("/records")
def list_records() -> list[dict[str, Any]]:
    with state_lock:
        return store.all_records()


@app.post("/records", status_code=status.HTTP_201_CREATED)
def insert_record(request: RecordRequest) -> dict[str, Any]:
    _validate_record(request.record)
    with state_lock:
        try:
            store.insert(request.id, request.record)
            _synchronize_semantic()
            _save_indexes()
        except KeyError as exc:
            raise HTTPException(status_code=409, detail=str(exc))
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc))
    return {"id": request.id, "record": request.record}


@app.post("/records/bulk", status_code=status.HTTP_201_CREATED)
def insert_bulk(request: BulkRecordRequest) -> dict[str, Any]:
    for record_id, record in request.records:
        if not record_id:
            raise HTTPException(status_code=422, detail="Record IDs must be non-empty strings")
        _validate_record(record)

    with state_lock:
        try:
            inserted = store.insert_many(request.records)
            _synchronize_semantic()
            _save_indexes()
        except KeyError as exc:
            raise HTTPException(status_code=409, detail=str(exc))
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc))
    return {"inserted": inserted}


@app.get("/records/{record_id}")
def read_record(record_id: str) -> dict[str, Any]:
    with state_lock:
        try:
            record = store.read(record_id)
        except KeyError:
            raise HTTPException(status_code=404, detail=f"Record not found: {record_id}")
    return {"id": record_id, "record": record}


@app.put("/records/{record_id}")
def replace_record(record_id: str, request: RecordReplaceRequest) -> dict[str, Any]:
    _validate_record(request.record)
    with state_lock:
        try:
            store.update(record_id, request.record)
            _synchronize_semantic()
            _save_indexes()
        except KeyError:
            raise HTTPException(status_code=404, detail=f"Record not found: {record_id}")
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc))
    return {"id": record_id, "record": request.record}


@app.delete("/records/{record_id}", status_code=status.HTTP_204_NO_CONTENT)
def delete_record(record_id: str) -> None:
    with state_lock:
        try:
            store.delete(record_id)
            _synchronize_semantic()
            _save_indexes()
        except KeyError:
            raise HTTPException(status_code=404, detail=f"Record not found: {record_id}")


@app.post("/search/neural")
def neural_search(request: NeuralSearchRequest) -> list[dict[str, Any]]:
    with state_lock:
        return store.search(
            request.query,
            top_k=request.top_k,
            latent_weight=request.latent_weight,
        )


@app.post("/search/semantic")
def semantic_search(request: SemanticSearchRequest) -> list[dict[str, Any]]:
    with state_lock:
        return semantic.search(request.query, top_k=request.top_k)


@app.post("/search/hybrid")
def hybrid_search(request: HybridSearchRequest) -> list[dict[str, Any]]:
    if request.neural_weight == 0 and request.semantic_weight == 0:
        raise HTTPException(status_code=422, detail="At least one engine weight must be greater than zero")

    with state_lock:
        engine = HybridSearch(
            store,
            semantic,
            rrf_constant=request.rrf_constant,
            neural_weight=request.neural_weight,
            semantic_weight=request.semantic_weight,
        )
        return engine.search(
            request.query,
            top_k=request.top_k,
            neural_query=request.neural_query,
            semantic_query=request.semantic_query,
        )


@app.post("/persistence/save")
def save_indexes() -> dict[str, str]:
    with state_lock:
        _save_indexes()
    return {
        "database": str(DB_PATH),
        "semantic": str(_semantic_checkpoint_path(DB_PATH)),
    }
