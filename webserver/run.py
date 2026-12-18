"""Run the NeuralStore FastAPI server with uvicorn."""

import uvicorn


if __name__ == "__main__":
    uvicorn.run("webserver.app:app", host="0.0.0.0", port=8001, reload=True)
