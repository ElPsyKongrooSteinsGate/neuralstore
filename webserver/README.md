# NeuralStore FastAPI Server

## Install

```bash
pip install -r requirements.txt
pip install fastapi uvicorn
```

## Run

```bash
python -m webserver.run
```

Open the interactive API documentation at <http://localhost:8001/docs>.

## Configuration

- `NEURALSTORE_DB`: database checkpoint path. Default: `neuralstore.pt`
- `NEURALSTORE_MODEL`: optional local embedding model path
- `NEURALSTORE_CORS_ORIGINS`: comma-separated allowed origins. Default: `*`

Example:

```bash
NEURALSTORE_DB=my-store.pt python -m webserver.run
```

## Main endpoints

- `GET /health`
- `GET /records`
- `POST /records`
- `POST /records/bulk`
- `GET /records/{id}`
- `PUT /records/{id}`
- `DELETE /records/{id}`
- `POST /search/neural`
- `POST /search/semantic`
- `POST /search/hybrid`
- `POST /persistence/save`
