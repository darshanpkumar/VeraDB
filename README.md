# VeraDB

VeraDB is a small RAG platform with a custom vector database engine.

It has two parts:

1. **Vector DB engine** – HNSW graph, KD-Tree and brute force search with
   cosine, Euclidean and Manhattan metrics, built from scratch.
2. **Document RAG layer** – PDF upload, text chunking, sentence-transformer
   embeddings, vector retrieval, and answer synthesis with Gemini.

## Stack

- Backend: Python 3.10+, FastAPI, NumPy, SentenceTransformers, PyMuPDF,
  google-genai
- Frontend: React 19, Vite, Tailwind CSS v4

## Project layout

```
backend/
  app.py                FastAPI app and entrypoint
  algorithms/           brute_force.py, kdtree.py, hnsw.py
  database/vector_db.py Vector DB core (insert, search, delete, stats)
  metrics/              cosine.py, euclidean.py, manhattan.py
  models/               vector_item.py
  routes/               vector_routes.py (REST endpoints)
  schemas/              Pydantic request models
  services/             pdf, chunking, embedding, LLM and RAG services
tests/                  unittest suite
frontend-react/         React UI (Vite)
```

## Setup

### 1. Backend

From the project root:

```bash
python -m venv .venv
source .venv/Scripts/activate   # Windows Git Bash
# source .venv/bin/activate     # macOS / Linux
pip install -r requirements.txt
```

Create a `.env` file in the project root with your Gemini key:

```
GEMINI_API_KEY=your_key_here
```

The key is only needed for `/ask`. The rest of the API starts and works
without it.

### 2. Frontend

```bash
cd frontend-react
npm install
```

## Run

Backend (port 8000):

```bash
python -m backend.app
```

This runs uvicorn with reload on `http://127.0.0.1:8000`. You can also use:

```bash
uvicorn backend.app:app --host 127.0.0.1 --port 8000 --reload
```

Frontend (port 5173):

```bash
cd frontend-react
npm run dev
```

Open `http://localhost:5173`.

## API endpoints

| Method | Path | Purpose |
| --- | --- | --- |
| GET | `/` | Health message |
| POST | `/insert` | Insert `{id, vector}` |
| POST | `/insert_text` | Embed text and insert it |
| POST | `/search` | Search with `{query, algorithm, metric, top_k}` |
| POST | `/search_text` | Embed text and return the best match |
| POST | `/upload_pdf_file` | Upload a PDF (multipart `file`) |
| POST | `/upload_pdf` | Index a PDF from a server path |
| POST | `/ask` | Ask a question (`{question, algorithm, metric, top_k}`) |
| GET | `/chunks` | Chunk text with 2D map coordinates |
| GET | `/stats` | Vector count and index status |
| GET | `/algorithms` | Supported algorithms and metrics |
| DELETE | `/delete/{vector_id}` | Delete a vector by id (int or `chunk_N`) |

Algorithms: `brute_force`, `kd_tree`, `hnsw`.
Metrics: `cosine`, `euclidean`, `manhattan`.

## Tests

```bash
python -m unittest discover tests
```
