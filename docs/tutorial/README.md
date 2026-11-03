# Tutorial: Use NeuralStore and SemanticIndex together

This tutorial demonstrates two independent searches over the same sample records. `NeuralStore` handles JSON-shaped queries using its learned latent and hashed-feature similarities. `SemanticIndex` handles text queries by embedding record text and comparing it with the query embedding.

**This is not yet a unified hybrid-search implementation.** `main.py` has no command that calls both indexes or merges their rankings. The sample prints each engine's results separately. Each index has its own record collection and checkpoint, so writes must be sent to both explicitly. A supervised classifier is also included as a separate component; it learns only when explicitly trained on labeled examples.

## 1. Set up the environment

From the repository root, install the dependencies in your active Python environment. Install the PyTorch build suitable for your machine using the guidance at [pytorch.org](https://pytorch.org/get-started/locally/), then install the project requirements:

```text
python -m pip install -r requirements.txt
```

The repository includes model files at `model/embedding_model/all-minilm-l6-v2/`. The sample script uses those files by default. If the transformer package or local model cannot be loaded, `SemanticIndex` falls back to deterministic hash-based vectors. That fallback works without a transformer, but it does not provide the same paraphrase understanding as MiniLM.

## 2. Run the sample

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

The script prints which embedding mode it used. It also shows both query styles: a JSON-shaped query for `NeuralStore` and natural-language text for `SemanticIndex`. Similarity scores are meaningful only within their respective index; do not compare a score from one engine directly with a score from the other.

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

## 3. Understand the current data flow

The sample has three stages:

1. Define JSON records once in `docs/sample_script/hybrid_search.py`.
2. Insert those records into each engine with `insert_many()`.
3. Query each engine with the input form suited to it and inspect the ranked results.

Conceptually:

```text
                         same source records
                          /               \
                         v                 v
                  NeuralStore         SemanticIndex
                  JSON features       text embeddings
                  JSON query          natural-language query
```

`NeuralStore` retains its exact records and performs online training when records are inserted. `SemanticIndex` converts records to text and caches one normalized embedding per record. Its `search()` embeds the query and ranks records by vector similarity. The current example does not combine these scores or rankings into one result list.

## 4. Keep both indexes in sync

Neither index automatically updates the other. When adding a record to an application that uses both, insert it into both indexes. For removal, call `delete()` on both. `NeuralStore` supports `update()`; `SemanticIndex` currently does not, so replace a semantic record by deleting its old entry and inserting the replacement.

```python
record_id = "new-record"
record = {"name": "Morgan", "focus": "database reliability"}

neural.insert(record_id, record)
semantic.insert(record_id, record)

# Later, remove it from both:
neural.delete(record_id)
semantic.delete(record_id)
```

Use a single source of truth (such as your application database or an ingestion function) to avoid the indexes diverging if one operation fails.

## 5. Save and load checkpoints

The two engines save separate checkpoints. The sample script's `--save` option writes `neuralstore.sample.pt` and `neuralstore.semantic.sample.pt` in the current directory.

```python
from src.neuralstore import NeuralStore
from src.semantic_index import SemanticIndex

neural = NeuralStore.load("neuralstore.sample.pt")
semantic = SemanticIndex.load("neuralstore.semantic.sample.pt")

print(neural.search({"focus": "distributed systems"}, top_k=2))
print(semantic.search("Who works on distributed systems?", top_k=2))
```

A semantic checkpoint stores the record vectors and the model path used to build them. Keep the local model assets available at that path when loading transformer-backed checkpoints so new queries are encoded in the same vector space.

## 6. Future integrated hybrid search

An integrated version could add a CLI operation that runs a structured query through `NeuralStore` and a text query through `SemanticIndex`, then fuses the ranked lists. Reciprocal-rank fusion is one possible approach because the two engines' similarity scores are not directly comparable. A complete implementation should also synchronize inserts, updates, and deletes; define recovery behavior if one index update fails; persist each index separately; and validate ranking quality with labeled relevance data. These are future implementation items, not behavior provided by the current sample or CLI.

## API summary

| Operation | NeuralStore | SemanticIndex |
| --- | --- | --- |
| Add one record | `insert(id, record)` | `insert(id, record)` |
| Add records in a batch | `insert_many(records)` | `insert_many(records)` |
| Search | `search(json_query, top_k=...)` | `search(text_or_json, top_k=...)` |
| Update a record | `update(id, record)` | Delete then insert |
| Delete a record | `delete(id)` | `delete(id)` |
| Persistence | `save(path)` / `load(path)` | `save(path)` / `load(path)` |
