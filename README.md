# NeuralStore — Adaptive Neural Associative Memory

NeuralStore is an experimental hybrid neural database implemented in Python and PyTorch. It stores JSON-compatible records exactly in memory, learns compact vector representations from their fields, and ranks records by similarity to a query. It also maintains a recurrent state over the sequence of inserted or updated records.

> **Status:** educational prototype. The neural components are experimental; this is not a production database or a substitute for a vector database with a persistent index, transactions, or concurrency controls.

## Features

- Exact in-memory record operations: insert, read, update, delete, list, and predicate-based filtering.
- Deterministic feature encoding for nested dictionaries, lists/tuples, strings, numbers, booleans, and null values.
- Learned record embeddings with gated field pooling and an autoencoder-style reconstruction objective.
- Online optimization with replay samples from stored records.
- A recurrent state update with a learned importance score and a next-latent prediction head.
- Similarity search combining learned latent similarity and hashed-feature similarity.
- Optional semantic text indexing via a separate `SemanticIndex` layer using local transformer embeddings when available.
- Optional supervised text classification with TF-IDF and Logistic Regression.
- Checkpoint save/load, with optional save-after-mutation behavior.

## Requirements

- Python 3.10 or newer (the implementation uses modern type-annotation syntax).
- PyTorch.
- Transformers for MiniLM-based semantic embeddings; the semantic index has a hash-based fallback.
- scikit-learn for the optional TF-IDF and Logistic Regression classifier.

Install PyTorch using the instructions appropriate for your operating system and hardware at [pytorch.org](https://pytorch.org/get-started/locally/). The dependency is listed in `requirements.txt`; application modules live under `src/`.

## Project layout

```text
src/
    neuralstore.py    Core storage engine and neural model
    semantic_index.py Optional semantic text index using local embeddings
    classifier.py     Supervised TF-IDF text classifier
    analytics/        Database, search, training, and integrity analytics
main.py              Command-line interface
benchmark.py         Performance benchmark
data/
    import_json.py     JSON import helper
    samples/           Example JSON records and labeled classifier data
tests/               Automated regression and integration tests
model/               ML/AI model assets (currently includes a local embedding model)
README.md            Documentation
requirements.txt     Python dependencies
```

The model files under `model/embedding_model/all-minilm-l6-v2/` are stored as model assets. The current NeuralStore implementation does **not** load that embedding model; record features are presently produced by `MixedFeatureEncoder` and the trainable `NeuralModel` in `src/neuralstore.py`. Model assets may have their own license and usage terms, separate from this project's license.

## Semantic and hybrid search

The project includes a separate `SemanticIndex` for natural-language retrieval. It complements `NeuralStore` rather than replacing it: use `NeuralStore` for exact record storage, structured queries, and recurrent sequence modeling, and use `SemanticIndex` for text-to-record semantic lookup.

The CLI now provides `semantic-search` and `hybrid-search`. Hybrid search queries both engines and combines their ranked lists with reciprocal-rank fusion (RRF), avoiding direct comparison of similarity scores with different scales. Record mutations through the CLI are mirrored into the semantic index, which is stored in a separate checkpoint named alongside the database (for example, `neuralstore.semantic.pt`). The NeuralStore checkpoint remains the source of truth; when the app loads, missing or stale semantic entries are reconciled from it. Existing semantic embeddings are retained where possible.

Semantic queries use the bundled MiniLM model when available during first-time index setup. If the transformer model cannot load, `SemanticIndex` uses its deterministic hash fallback, which is not equivalent to transformer semantic understanding.

```python
from src.semantic_index import SemanticIndex

index = SemanticIndex(
    model_name_or_path="model/embedding_model/all-minilm-l6-v2",
    seed=7,
)
index.insert_many([
    ("ada", {"name": "Ada", "role": "engineer", "focus": "distributed systems"}),
    ("linus", {"name": "Linus", "role": "maintainer", "focus": "operating systems"}),
    ("tariq", {"name": "Tariq", "role": "scientist", "focus": "machine learning"}),
])

matches = index.search("software engineer building distributed systems", top_k=2)
for match in matches:
    print(match["id"], match["score"], match["record"])
```

When `SemanticIndex` is given a local model path, it loads the transformer for embeddings if possible. Without a model path, or if the model cannot be loaded, the index falls back to deterministic hash-based embeddings so the semantic layer still works in lightweight environments.

`SemanticIndex` supports `insert`, `insert_many`, `delete`, `search`, `save`, and `load`, and it stores its own checkpoint in a separate `.pt` file so the two search engines can be used independently.

Try the application commands:

```text
python main.py semantic-search "Find someone who builds operating systems"
python main.py hybrid-search "Find someone who builds operating systems" --top-k 3
python main.py hybrid-search "distributed systems" --neural-query "{\"focus\": \"distributed systems\"}"
```

The interactive prompt also supports `semantic-search` and `hybrid-search`. Hybrid results show the fused score, each engine's rank, and the original record. The RRF fused score is a ranking score, not a probability.

For a runnable example and step-by-step guide, see the [search sample script](docs/sample_script/hybrid_search.py) and [tutorial](docs/tutorial/README.md).

For the separate classifier, see [the training sample](docs/sample_script/train_classifier.py), [labeled sample dataset](data/samples/classifier_training.json), and [classifier tutorial](docs/tutorial/README.md#train-and-use-the-classifier). The classifier requires an explicit training call with labeled examples; inserting into either index does not train it. The bundled labels are synthetic demonstration data, not evidence of real-world accuracy. Use representative labeled examples for your task and evaluate on separate held-out examples before relying on predictions; returned probabilities are not guaranteed to be calibrated confidence scores.

## Quick start

```python
from src.neuralstore import NeuralStore

store = NeuralStore(seed=7)
store.insert("user-001", {"name": "Ada", "role": "engineer", "active": True})
store.insert("user-002", {"name": "Linus", "role": "maintainer", "active": True})

print(store.read("user-001"))

matches = store.search({"role": "engineer"}, top_k=3)
for match in matches:
    print(match["id"], match["score"], match["record"])

store.save("neuralstore.pt")
restored = NeuralStore.load("neuralstore.pt")
```

Insertion and update perform online training, so they are more computationally expensive than ordinary dictionary operations. The first record has no preceding record for sequence-prediction training. Use `insert_many()` or `import-json` for bulk data: records are trained in mini-batches and learned search keys are refreshed once after the batch.

## Command-line usage

Run `python main.py` from Command Prompt to open the interactive prompt. It supports `add`, `import-json`, `read`, `update`, `delete`, `search`, `semantic-search`, `hybrid-search`, `benchmark`, `stats`, analytics commands, `list`, and `quit`. Structured and hybrid queries can be JSON; semantic queries are natural-language text. The CLI loads `neuralstore.pt` and its paired semantic checkpoint when available and saves both after record mutations.

One-shot commands are also available. Put `--db <checkpoint>` before the command to select a different checkpoint:

```text
python main.py add user-001 "{\"name\": \"Ada\", \"role\": \"engineer\"}"
python main.py import-json records.json
python main.py read user-001
python main.py search "{\"role\": \"engineer\"}" --top-k 3
python main.py semantic-search "Find someone who builds operating systems" --top-k 3
python main.py hybrid-search "Find someone who builds operating systems" --top-k 3
python main.py --db sample_neuralstore.pt benchmark --mode semantic --query "operating systems" --iterations 100
python main.py --db sample_neuralstore.pt benchmark --mode hybrid --query "operating systems" --neural-query "{\"focus\": \"operating systems\"}" --iterations 100
python main.py stats
python main.py analytics importance
python main.py analytics integrity
python main.py analytics search "{\"role\": \"engineer\"}" --top-k 5
python main.py benchmark --iterations 100
python main.py analytics training --last 100
python main.py analytics evaluate evaluation_queries.json --top-k 5
python main.py list
```

Use `python main.py --help` to see the command options.

`stats` reports record and unique-ID counts, training steps, the latest loss, latent dimensions, serialized record payload sizes, common field occurrences, leaf value types, and null/empty values. Field counts are occurrences, not record coverage. The payload size excludes checkpoint and model overhead. The same report is available by entering `stats` in the interactive prompt.

`analytics importance` summarizes valid record importance scores and lists up to five highest- and lowest-scoring IDs. Scores that are non-finite or outside `[0, 1]` are excluded and shown separately. Importance is an estimate of reconstruction difficulty for the current model, not an objective measure of business value or usefulness. Use `analytics importance` in the interactive prompt for the same report.

`analytics integrity` checks consistency between records, feature tensors, cached latent and feature keys, search matrices, importance scores, and model parameters. It reports missing/orphaned data, invalid tensor shapes or values, and mismatched matrix rows. The command is read-only: it does not repair the store, reload checkpoints, or assess semantic search quality. It is also available as `analytics integrity` in the interactive prompt.

`analytics search` shows latent and feature similarities for the top matches, compares top-k rankings at latent weights 0, 0.25, 0.5, 0.75, and 1.0, and marks high feature-similarity candidates as possible near-duplicates. The near-duplicate threshold is a heuristic, not proof of duplicate content. Ranking comparisons do not measure relevance; evaluating retrieval quality requires labeled queries or another explicit relevance rule. In the interactive prompt, enter `analytics search`, then provide the JSON query and desired result count.

`benchmark` measures search latency on the selected checkpoint without changing either index. The default `--mode neural` measures NeuralStore; `--mode semantic` measures SemanticIndex; and `--mode hybrid` measures both searches plus reciprocal-rank fusion. Each report shows median and p95 latency and throughput. One warm-up search is excluded. For semantic/hybrid benchmarks, use `--query`; hybrid mode also accepts `--neural-query` as JSON. Use the root `benchmark.py` when comparing single and bulk insertion across synthetic dataset sizes. Timings are local, approximate, and depend on whether the transformer model is loaded.

`analytics training` summarizes the recent combined training-loss history. NeuralStore retains up to 5,000 recent loss values in memory and checkpoints; older checkpoints without loss history remain loadable, but show no historical points. This history records the combined training loss only and does not establish generalization or retrieval quality.

`analytics evaluate` measures labeled retrieval using mean Precision@K, Recall@K, and Mean Reciprocal Rank (MRR). Provide a JSON array where every item has a query and a non-empty list of relevant record IDs, for example:

```json
[
    {"query": {"role": "engineer"}, "relevant_ids": ["user-001", "user-003"]},
    {"query": {"role": "maintainer"}, "relevant_ids": ["user-002"]}
]
```

The evaluation file is supplied by the user; example IDs must match the evaluation dataset. Metrics depend on the quality of those relevance labels.

This repository includes a small example at `evaluation_queries.json` for the bundled sample records. Try it with:

```text
python main.py --db sample_neuralstore.pt analytics evaluate evaluation_queries.json --top-k 5
```

This example expects `sample_neuralstore.pt` to contain the three bundled sample records. If you have not created that checkpoint yet, import them first using the sample-data instructions below.

## Draft benchmark

Run `python benchmark.py` to measure approximate single-record insert latency, bulk-insert total/per-record time, and search latency at several record counts. By default, it tests 100, 500, and 1,000 records and reports median and p95 timings where applicable. This is a local microbenchmark draft, not a rigorous performance test; results vary with hardware, Python/PyTorch builds, and system load. It creates temporary in-memory stores and does not modify the saved database.

You can choose sizes and reduce the work for a quick check:

```text
python benchmark.py --sizes 10 50 --search-repeats 5
```

#### Example benchmark results

One local run produced the following results (times are approximate and machine-dependent):

| Records | Insert median | Insert p95 | Search median | Search p95 | Training steps |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 100 | 21.32 ms | 44.86 ms | 2.78 ms | 3.60 ms | 100 |
| 500 | 86.94 ms | 174.98 ms | 11.95 ms | 16.38 ms | 500 |
| 1,000 | 177.21 ms | 359.10 ms | 24.00 ms | 28.95 ms | 1,000 |

These are pre-optimization baseline figures from a single draft run, not a statistically rigorous benchmark. Search latency rises with record count because search still compares against every stored record, although similarities are now computed with vectorized tensor operations. Individual `insert()` calls still train and refresh the keys; bulk `insert_many()` and JSON imports amortize the refresh and train records in mini-batches. Re-run the benchmark on the target machine after changes before using figures for capacity planning.

The `import-json` command accepts three JSON formats. The recommended format for one record is an object with an `id` and a `record` property. The `record` can contain any valid JSON data, including nested objects and arrays:

```json
{
    "id": "user-001",
    "record": {
        "name": "Ada",
        "role": "engineer",
        "active": true,
        "details": {
            "city": "London"
        }
    }
}
```

For multiple records, use a list of objects with `id` and `record` properties:

```json
[
    {"id": "user-001", "record": {"name": "Ada", "role": "engineer"}},
    {"id": "user-002", "record": {"name": "Linus", "role": "maintainer"}}
]
```

Alternatively, provide a JSON object mapping record IDs directly to record values:

```json
{
    "user-001": {"name": "Ada", "role": "engineer"},
    "user-002": {"name": "Linus", "role": "maintainer"}
}
```

The importer validates the file and rejects IDs that already exist rather than replacing stored records. Each ID must be a non-empty string, and record values must be valid JSON data. Import a file with:

```text
python main.py import-json records.json
```

### Import and search the included sample

The sample file at `data/samples/sampledata.json` contains three records, including IDs `sampledata`, `telemetry-994`, and `supply-chain-logistics-8821`. From the project directory in Windows Command Prompt, import them into a separate checkpoint and search for the store ID:

```text
python main.py --db sample_neuralstore.pt import-json data/samples/sampledata.json
python main.py --db sample_neuralstore.pt search "{\"record_metadata\": {\"store_id\": \"NYC-FLAGSHIP-04\"}}" --top-k 3
python main.py --db sample_neuralstore.pt read sampledata
```

The `--db` option keeps this example's data in `sample_neuralstore.pt` rather than mixing it with the default `neuralstore.pt` database. Run the import command only once for that checkpoint; importing again will report that the record IDs already exist.

## Tests

Run the regression tests from the project directory with:

```text
python -m unittest discover -s tests -v
```

The tests cover batch insertion, JSON import, search ranking, update/delete behavior, and checkpoint save/load. One integration test imports the actual `data/samples/sampledata.json` file into a temporary store, reads and searches records, updates and deletes records, and verifies that the changes survive checkpoint reload. Temporary checkpoints are used, so the tests do not modify your regular database files.

## Technical specification

### Architecture

#### 1. `MixedFeatureEncoder`

Transforms one JSON-like record into a pair of tensors:

- `fields`: shape `[max_fields, field_dim]`, `float32`.
- `mask`: shape `[max_fields]`, `float32`; `1` indicates a populated field slot.

Nested dictionaries are flattened into dotted field paths; list entries share a `[]` path. Field and value tokens are mapped into fixed-size vectors using BLAKE2b hashing with signed contributions. Strings contribute a normalized category token, word tokens, and adjacent-word bigrams. Finite numbers contribute a presence feature and a bounded magnitude feature. Each field vector is L2-normalized.

The flattened fields are sorted deterministically and truncated to `max_fields`. Consequently, later fields can be omitted when a record has more than the configured limit, and hash collisions are possible by design.

#### 2. `NeuralModel`

The model contains:

- A shared per-field projection and sigmoid gate.
- Masked mean pooling and a projection into a normalized latent vector of size `latent_dim`.
- A decoder that reconstructs the mean input feature vector.
- An importance head that outputs a value in `[0, 1]`.
- A gated recurrent state transition.
- A predictor for the next latent representation.

The importance target is derived from the current record's reconstruction error, scaled and clamped to `[0, 1]`. During state updates, a larger importance value moves the retention gate toward preserving the previous state.

#### 3. `NeuralStore`

The store maintains separate in-memory mappings for original records, encoded features, learned memory keys, cached normalized feature vectors, and importance values. `insert()` and `update()` run a configurable number of optimization steps using reconstruction loss, an adjacent-record prediction loss when a previous latent exists, and importance-estimation loss. `insert_many()` validates the full batch first, trains records in mini-batches while retaining their input order for stream state, then refreshes learned keys in bounded batches. The optimizer is AdamW and gradients are clipped.

Search computes cosine similarities between the query and each record in both latent space and encoded-feature space. Per-record scores use vectorized tensor operations, but the current implementation still scans all records. The final score is:

`score = latent_weight * latent_score + (1 - latent_weight) * feature_score`

Results are sorted in descending score order. Similarity quality depends on the data, model dimensions, and training history; it is not guaranteed to represent semantic relevance.

### Public API

| Method | Behavior |
| --- | --- |
| `NeuralStore(...)` | Creates an empty store and model. |
| `insert(record_id, record)` | Adds one new record and trains online. Raises `ValueError` for an invalid ID or non-JSON-serializable value, and `KeyError` if the ID already exists. |
| `insert_many(records)` | Validates and inserts a list of `(record_id, record)` pairs, trains in mini-batches, and refreshes search keys once. Returns the number inserted. |
| `read(record_id)` | Returns the stored record; raises `KeyError` if absent. |
| `update(record_id, record)` | Replaces an existing record and trains online; raises `KeyError` if absent. |
| `delete(record_id)` | Removes an existing record; raises `KeyError` if absent. |
| `filter(predicate)` | Returns records for which `predicate(record_id, record)` is true. |
| `all_records()` | Returns all records as `{"id": ..., "record": ...}` dictionaries in insertion order. |
| `search(query, top_k=5, latent_weight=0.8)` | Returns up to `top_k` ranked matches, including component scores and importance. `latent_weight` must be in `[0, 1]`. |
| `predict_next_latent()` | Returns a list representing the predicted next latent vector from the current stream state. |
| `save(path="neuralstore.pt")` | Saves a checkpoint containing records, model/optimizer state, and training metadata. |
| `NeuralStore.load(path="neuralstore.pt")` | Restores a checkpoint created by the same supported code version. |

### Constructor defaults

`NeuralStore` defaults to `field_dim=64`, `max_fields=32`, `hidden_dim=96`, `latent_dim=32`, `learning_rate=1e-3`, `replay_batch_size=16`, `online_steps=3`, and `seed=7`. `autosave_path` defaults to `None`; when set, successful inserts, updates, and deletes save a checkpoint to that path.

### Persistence and ordering

Records are serialized as JSON in the checkpoint, while model and optimizer tensors are saved with PyTorch. Checkpoint loading currently requires the stored version to match the implementation's `VERSION`. Feature encoding is deterministic, but learned embeddings depend on model weights and training history. Stream state follows record insertion order and is rebuilt after updates and deletes.

## Limitations and considerations

- All records and derived vectors are held in memory; search scans every record, so it is linear in the number of records.
- This implementation is single-process and provides no transaction, locking, or concurrent-write guarantees.
- `read()` returns the stored Python object directly. Mutating that object externally bypasses feature regeneration and model training; use `update()` to make changes visible to the store's derived representations.
- `delete()` removes the record and its associated feature/key entries and rebuilds sequential state, but does not retrain the model.
- Training occurs on insert/update and can be slow for large records or high `online_steps` values.
- Feature hashing can collide, and the fixed `max_fields` limit truncates records with many flattened fields.
- Importance is a learned reconstruction-surprise estimate, not a calibrated or human-verified measure of importance.
- Checkpoints should only be loaded from trusted sources. Keep backups of important data.

## Future updates

The following improvements are planned for evaluation if NeuralStore progresses beyond its experimental status:

- Persistent storage and indexed retrieval for datasets that do not fit in memory.
- Transaction support, locking, rollback, and concurrent multi-user operations.
- Authentication, authorization, encryption, audit logging, and secure checkpoint handling.
- Database safety features such as backups, replication, recovery, migrations, and schema validation.
- Distributed operation, horizontal scaling, and predictable query performance.
- A stable API and production-ready integrations for Python and other applications.
- Monitoring, observability, operational metrics, and automated health checks.
- Larger-scale benchmarking and representative relevance testing before neural rankings are used for decisions.
- Configurable model lifecycle management, including versioning, retraining, evaluation, and rollback.
- Hardware acceleration and approximate-nearest-neighbor indexing for large datasets.

These features are not yet implemented. NeuralStore should remain an educational, research, and prototyping tool until these capabilities are designed, implemented, and independently tested.

## License

This project is released under the permissive [MIT License](LICENSE). You may use, copy, modify, distribute, sublicense, and sell copies of the software, provided the copyright and permission notice is included. The software is provided without warranty; see [LICENSE](LICENSE) for the full terms.

## Responsible and community-friendly use

Use NeuralStore lawfully and responsibly. Respect privacy, data-protection requirements, intellectual-property rights, and the rights of people whose data you process. Do not use the project to facilitate unlawful discrimination, harassment, surveillance, or other harmful activity. Be transparent with users about how data and automated similarity results are used, and review consequential decisions with appropriate human judgment.

These are community expectations and responsible-use guidance; they do not add restrictions to or replace the MIT License. This project is experimental and does not provide legal, privacy, or compliance advice. You are responsible for evaluating whether your use complies with applicable laws and obligations.
