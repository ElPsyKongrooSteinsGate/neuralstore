# Tutorial: Use NeuralStore and SemanticIndex together

This tutorial shows semantic search and integrated hybrid search through the application CLI. `NeuralStore` handles JSON-shaped queries using its learned latent and hashed-feature similarities. `SemanticIndex` handles text queries by embedding record text and comparing it with the query embedding. Hybrid search fuses both result rankings with reciprocal-rank fusion.

The indexes have separate checkpoints, but CLI record mutations are mirrored to both. The NeuralStore checkpoint is authoritative and is used to rebuild a stale semantic index. A supervised classifier is also included as a separate component; it learns only when explicitly trained on labeled examples.

## 1. Set up the environment

From the repository root, install the dependencies in your active Python environment. Install the PyTorch build suitable for your machine using the guidance at [pytorch.org](https://pytorch.org/get-started/locally/), then install the project requirements:

```text
python -m pip install -r requirements.txt
```

The repository includes model files at `model/embedding_model/all-minilm-l6-v2/`. The sample script uses those files by default. If the transformer package or local model cannot be loaded, `SemanticIndex` falls back to deterministic hash-based vectors. That fallback works without a transformer, but it does not provide the same paraphrase understanding as MiniLM.

## 2. Run the search commands

From the repository root:

```text
python docs/sample_script/hybrid_search.py
```

To provide a different natural-language query and limit the number of results:

```text
python docs/sample_script/hybrid_search.py --query "Find someone who builds operating systems" --top-k 2
```

To deliberately use the hash-based fallback, or to save separate example checkpoints:

```text
python docs/sample_script/hybrid_search.py --hash-only
python docs/sample_script/hybrid_search.py --save
```

Run the app's semantic search and hybrid search from the repository root:

```text
python main.py semantic-search "Find someone who builds operating systems"
python main.py hybrid-search "Find someone who builds operating systems" --top-k 2
```

Use a JSON-shaped query for the NeuralStore leg while keeping natural language for the semantic leg:

```text
python main.py hybrid-search "Find someone who builds distributed systems" --neural-query "{\"focus\": \"distributed systems\"}"
```

Hybrid results use reciprocal-rank fusion because latent and transformer similarity scores are not on a directly comparable scale. The displayed fused score is a ranking score, not a probability.

## Benchmark semantic and hybrid search

Use the `benchmark` command with `--mode semantic` or `--mode hybrid`. Give the benchmark a query representative of your workload; for hybrid mode, optionally supply a separate JSON query for NeuralStore:

```text
python main.py --db sample_neuralstore.pt benchmark --mode semantic --query "operating systems" --iterations 100
python main.py --db sample_neuralstore.pt benchmark --mode hybrid --query "Find operating system maintainers" --neural-query "{\"focus\": \"operating systems\"}" --iterations 100
```

The report includes median latency, p95 latency, and searches per second. It performs one untimed warm-up, then times the selected operation; hybrid timing includes both engine searches and rank fusion. Benchmarking is read-only and does not save or change either index. Results are hardware-, model-, and dataset-dependent; compare runs made with the same model mode, query, record set, and environment.

## Train and use the classifier

The classifier is a separate supervised component based on TF-IDF features and Logistic Regression. Its training data is a JSON list of objects with `text` and `label` fields. The bundled dataset contains 36 synthetic examples across three demonstration labels: `engineer`, `maintainer`, and `scientist`.

Train the classifier from the repository root and run its built-in example predictions:

```text
python docs/sample_script/train_classifier.py
```

Classify your own text, or save the trained model separately:

```text
python docs/sample_script/train_classifier.py --text "I build backend APIs and cloud systems"
python docs/sample_script/train_classifier.py --save classifier.joblib
```

The dataset is at `data/samples/classifier_training.json`. To use another dataset, keep the same JSON structure and point `--dataset` at it:

```text
python docs/sample_script/train_classifier.py --dataset path/to/your_labeled_data.json
```

You can also use the API directly:

```python
from src.classifier import TextClassifier, load_labeled_dataset

texts, labels = load_labeled_dataset("data/samples/classifier_training.json")
classifier = TextClassifier().fit(texts, labels)
prediction = classifier.predict("I review pull requests and coordinate releases")
print(prediction["label"], prediction["confidence"])
```

Call `fit()` with labeled examples before `predict()`. Adding records to `NeuralStore` or `SemanticIndex` does not train this classifier; they perform their own learning/indexing independently. The returned probability is the model's estimate, not a guarantee or necessarily a calibrated confidence. The bundled synthetic dataset demonstrates the workflow and is not suitable for measuring real-world accuracy.

For real use, replace or extend the sample with representative examples from your domain, including realistic variations and enough examples for every label. Keep some labeled examples out of training, then measure prediction quality on that held-out set. Do not treat successful predictions on the bundled examples as evidence that the classifier will work on your data.

## 3. Understand the data flow

The sample has three stages:

1. Add or import records through the app; the CLI updates both indexes.
2. Use `semantic-search` for natural-language retrieval or `hybrid-search` for fused rankings.
3. Use `--neural-query` with `hybrid-search` when the structured NeuralStore query should differ from the text query.

Conceptually:

```text
                    same source records
                      /             \
                     v               v
              NeuralStore       SemanticIndex
               JSON query        text query
                     \             /
                      v           v
                   RRF fused ranking
```

`NeuralStore` retains exact records and performs online training when records are inserted. `SemanticIndex` converts records to text and caches one normalized embedding per record. The app combines the engines' rank positions using reciprocal-rank fusion; it does not add their raw similarity scores.

## 4. Index synchronization and persistence

When using the CLI, `add`, `import-json`, `update`, and `delete` update both indexes and save the semantic checkpoint next to the selected NeuralStore checkpoint. The NeuralStore database is treated as authoritative; on startup, missing or stale semantic entries are reconciled from it, preserving existing embeddings when possible. If using the Python APIs directly, synchronize both indexes yourself; `SemanticIndex.update()` refreshes an existing record's embedding.

```python
record_id = "new-record"
record = {"name": "Morgan", "focus": "database reliability"}

neural.insert(record_id, record)
semantic.insert(record_id, record)

# Later, remove it from both:
neural.delete(record_id)
semantic.delete(record_id)
```

Use a single source of truth (such as your application database or an ingestion function) when integrating the APIs into another application.

## 5. Save and load checkpoints

The two engines save separate checkpoints. In the CLI, the semantic checkpoint is named from the selected database path (for example, `neuralstore.pt` pairs with `neuralstore.semantic.pt`). The sample script's `--save` option writes `neuralstore.sample.pt` and `neuralstore.semantic.sample.pt` in the current directory.

```python
from src.neuralstore import NeuralStore
from src.semantic_index import SemanticIndex

neural = NeuralStore.load("neuralstore.sample.pt")
semantic = SemanticIndex.load("neuralstore.semantic.sample.pt")

print(neural.search({"focus": "distributed systems"}, top_k=2))
print(semantic.search("Who works on distributed systems?", top_k=2))
```

A semantic checkpoint stores the record vectors and the model path used to build them. Keep the local model assets available at that path when loading transformer-backed checkpoints so new queries are encoded in the same vector space.

## 6. Fusion behavior and future improvements

The current implementation uses equal-weight reciprocal-rank fusion with the standard rank constant of 60. Future improvements could expose engine weights in the CLI and evaluate fusion choices against labeled relevance data. Fused scores and model probabilities are different quantities and should not be interpreted interchangeably.

## API summary

| Operation | NeuralStore | SemanticIndex |
| --- | --- | --- |
| Add one record | `insert(id, record)` | `insert(id, record)` |
| Add records in a batch | `insert_many(records)` | `insert_many(records)` |
| Search | `search(json_query, top_k=...)` | `search(text_or_json, top_k=...)` |
| Update a record | `update(id, record)` | `update(id, record)` |
| Delete a record | `delete(id)` | `delete(id)` |
| Persistence | `save(path)` / `load(path)` | `save(path)` / `load(path)` |
