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

## 7. Run the FastAPI web server

The repository also exposes NeuralStore through a FastAPI HTTP API in `webserver/`. The server runs on port `8001` by default.

Install the HTTP dependencies, then start the server:

```text
python -m pip install -r requirements.txt
python -m webserver.run
```

Alternative uvicorn command:

```text
python -m uvicorn webserver.app:app --host 127.0.0.1 --port 8001
```

Open the interactive Swagger documentation:

- <http://127.0.0.1:8001/docs>
- <http://127.0.0.1:8001/redoc>

Check server health:

```text
http://127.0.0.1:8001/health
```

A healthy response includes the status, record count, database path, and whether the MiniLM transformer is enabled.

### Server configuration

Set environment variables before starting the server:

| Variable | Purpose | Default |
| --- | --- | --- |
| `NEURALSTORE_DB` | NeuralStore checkpoint path | `neuralstore.pt` |
| `NEURALSTORE_MODEL` | Optional local transformer model path | Bundled MiniLM model if present |
| `NEURALSTORE_CORS_ORIGINS` | Comma-separated allowed browser origins | `*` |

Windows Command Prompt example:

```text
set NEURALSTORE_DB=my-store.pt
set NEURALSTORE_MODEL=model\embedding_model\all-minilm-l6-v2
python -m webserver.run
```

The server loads the configured database and paired semantic checkpoint when it starts. CRUD mutations save both indexes automatically.

### API endpoints

| Method | Path | Purpose |
| --- | --- | --- |
| `GET` | `/health` | Report server health and index status |
| `GET` | `/records` | List all records |
| `POST` | `/records` | Insert one record |
| `POST` | `/records/bulk` | Insert multiple records |
| `GET` | `/records/{record_id}` | Read one record |
| `PUT` | `/records/{record_id}` | Replace one record |
| `DELETE` | `/records/{record_id}` | Delete one record |
| `POST` | `/search/neural` | Search with a JSON-shaped NeuralStore query |
| `POST` | `/search/semantic` | Search with natural-language text |
| `POST` | `/search/hybrid` | Fuse neural and semantic rankings |
| `POST` | `/persistence/save` | Save both checkpoints |

### Insert and read a record

Insert a record:

```text
POST /records
Content-Type: application/json

{
  "id": "api-user-1",
  "record": {
    "name": "Ada",
    "role": "engineer",
    "focus": "distributed systems"
  }
}
```

Read or delete it:

```text
GET /records/api-user-1
DELETE /records/api-user-1
```

The API returns `409` when an ID already exists, `404` when an ID is missing, and `422` for invalid JSON or invalid request values.

### Neural search

```text
POST /search/neural
Content-Type: application/json

{
  "query": {"role": "engineer"},
  "top_k": 5,
  "latent_weight": 0.8
}
```

`latent_weight` must be between `0` and `1`. Lower values favor hashed-feature similarity; higher values favor learned latent similarity.

### Semantic search

```text
POST /search/semantic
Content-Type: application/json

{
  "query": "Find someone who builds distributed systems",
  "top_k": 5
}
```

### Hybrid search

```text
POST /search/hybrid
Content-Type: application/json

{
  "query": {"focus": "distributed systems"},
  "semantic_query": "Find someone who builds distributed systems",
  "top_k": 5,
  "rrf_constant": 60,
  "neural_weight": 1.0,
  "semantic_weight": 1.0
}
```

You may also use `neural_query` separately when the NeuralStore query should differ from the shared query:

```text
{
  "query": "Find someone who builds distributed systems",
  "neural_query": {"focus": "distributed systems"},
  "top_k": 5
}
```

For API testing from PowerShell or Command Prompt, curl syntax varies. The simplest workflow is to use Swagger UI at `/docs`, select an endpoint, choose **Try it out**, enter the request body, and select **Execute**.

### cURL examples

For Windows Command Prompt and PowerShell, use `curl.exe` to avoid invoking the Windows curl alias:

```text
curl.exe http://127.0.0.1:8001/health
curl.exe http://127.0.0.1:8001/records
curl.exe http://127.0.0.1:8001/records/api-user-1
```

Insert a record:

```text
curl.exe -X POST http://127.0.0.1:8001/records -H "Content-Type: application/json" -d "{\"id\":\"api-user-1\",\"record\":{\"name\":\"Ada\",\"role\":\"engineer\",\"focus\":\"distributed systems\"}}"
```

Insert several records:

```text
curl.exe -X POST http://127.0.0.1:8001/records/bulk -H "Content-Type: application/json" -d "{\"records\":[[\"api-user-2\",{\"name\":\"Linus\",\"role\":\"maintainer\"}],[\"api-user-3\",{\"name\":\"Tariq\",\"role\":\"scientist\"}]]}"
```

Update and delete a record:

```text
curl.exe -X PUT http://127.0.0.1:8001/records/api-user-1 -H "Content-Type: application/json" -d "{\"record\":{\"name\":\"Ada\",\"role\":\"principal engineer\",\"focus\":\"cloud systems\"}}"

curl.exe -X DELETE http://127.0.0.1:8001/records/api-user-1
```

Run neural search:

```text
curl.exe -X POST http://127.0.0.1:8001/search/neural -H "Content-Type: application/json" -d "{\"query\":{\"role\":\"engineer\"},\"top_k\":5,\"latent_weight\":0.8}"
```

Run semantic search:

```text
curl.exe -X POST http://127.0.0.1:8001/search/semantic -H "Content-Type: application/json" -d "{\"query\":\"Find someone who builds distributed systems\",\"top_k\":5}"
```

Run hybrid search:

```text
curl.exe -X POST http://127.0.0.1:8001/search/hybrid -H "Content-Type: application/json" -d "{\"query\":{\"focus\":\"distributed systems\"},\"semantic_query\":\"Find someone who builds distributed systems\",\"top_k\":5,\"rrf_constant\":60,\"neural_weight\":1.0,\"semantic_weight\":1.0}"
```

Explicitly save both checkpoints:

```text
curl.exe -X POST http://127.0.0.1:8001/persistence/save
```

In Bash or another environment with standard `curl`, remove `.exe` and escape JSON quotes according to the shell. The Swagger UI at `/docs` also remains the simplest no-command-line option for testing endpoints.

## 8. Run the React frontend

The React interface is located in `frontend/`. It provides a browser-based dashboard for viewing records, inserting and deleting records, checking API health, and running all three search modes.

Start the FastAPI backend first:

```text
python -m uvicorn webserver.app:app --host 127.0.0.1 --port 8001
```

Then install the frontend dependencies and start Vite from another terminal:

```text
cd frontend
npm install
npm run dev -- --host 127.0.0.1
```

Open:

- Frontend: <http://127.0.0.1:5173>
- API documentation: <http://127.0.0.1:8001/docs>

The Vite development server uses port `5173`. The frontend communicates with FastAPI through the `/api` proxy configured in `frontend/vite.config.js`:

```text
Browser -> http://127.0.0.1:5173/api/... -> http://127.0.0.1:8001/...
```

This proxy avoids direct cross-origin API requests during development. To build the frontend for deployment:

```text
cd frontend
npm run build
npm run preview
```

The production build is written to `frontend/dist/`. When serving that directory from a separate host or web server, set `VITE_API_URL` to the public FastAPI base URL:

```text
set VITE_API_URL=http://127.0.0.1:8001
npm run dev -- --host 127.0.0.1
```

### Frontend features

- Displays API connection health, record count, semantic engine mode, and database status.
- Lists records as readable field cards instead of raw JSON objects.
- Adds records using a record ID and JSON-shaped record value.
- Deletes records through the API.
- Runs neural search with a structured JSON query.
- Runs semantic search with natural-language text.
- Runs hybrid search using reciprocal-rank fusion.
- Displays ranked results with the record ID, readable fields, and search score.

The frontend sends requests to FastAPI endpoints including `/health`, `/records`, `/search/neural`, `/search/semantic`, and `/search/hybrid`. Changes made through the interface are persisted by the backend and synchronized with both checkpoints.

### Checkpoint behavior

The server uses `NeuralStore` as the authoritative record source. At startup it reconciles the semantic index against the store and preserves valid existing semantic embeddings.

Record mutations write:

- The NeuralStore checkpoint: `NEURALSTORE_DB`
- The paired semantic checkpoint: for example, `neuralstore.semantic.pt`

Use `POST /persistence/save` to explicitly persist both indexes after bulk or direct changes.
