import os
import shutil
import tempfile
import uuid

from fastapi import APIRouter, File, HTTPException, UploadFile
import numpy as np

from backend.models.vector_item import VectorItem
from backend.schemas.pdf_schema import PDFRequest
from backend.schemas.question_schema import QuestionRequest
from backend.schemas.search_text_schema import SearchTextRequest
from backend.schemas.text_schema import TextRequest
from backend.schemas.vector_schema import SearchRequest, VectorRequest
from backend.services.embedding_services import embed
from backend.services.llm_service import LLMConfigurationError, ask_llm

# 💡 IMPORT SHARED DB INSTANCE FROM RAG_SERVICE (Prevents dual-instance state split)
from backend.services.rag_service import db, ingest_pdf

router = APIRouter()


@router.get("/")
def home():
    return {"message": "Welcome to VeraDB 🚀"}


@router.post("/insert")
def insert_vector(request: VectorRequest):
    vector = VectorItem(id=request.id, vector=request.vector)
    db.insert(vector)
    return {"message": "Vector inserted successfully."}


@router.post("/search")
def search_vector(request: SearchRequest):
    try:
        results = db.search(
            query_vector=request.query,
            algorithm=request.algorithm,
            metric=request.metric,
            top_k=request.top_k,
        )
    except ValueError as error:
        raise HTTPException(status_code=400, detail=str(error))

    return [
        {"id": str(item.id), "score": float(score)}
        for item, score in results
    ]


@router.get("/stats")
def stats():
    """Retrieve live health metrics, index statuses, and internal entry point profiles."""
    return db.get_statistics()


@router.delete("/delete/{vector_id}")
def delete_vector(vector_id: str):
    """Remove a vector point permanently across active in-memory collections."""
    if not db.delete(vector_id):
        raise HTTPException(status_code=404, detail="Vector not found.")
    return {"message": "Vector deleted successfully."}


@router.get("/algorithms")
def algorithms():
    """Expose active index configurations and geometric distance frameworks supported by the engine."""
    return {
        "algorithms": ["brute_force", "kd_tree", "hnsw"],
        "metrics": ["euclidean", "manhattan", "cosine"],
    }


@router.post("/insert_text")
def insert_text(request: TextRequest):
    vector_coordinates = embed(request.text)
    item = VectorItem(
        id=request.id,
        vector=vector_coordinates,
        metadata={"text": request.text},
    )
    db.insert(item)
    return {
        "message": (
            "Text embedded and stored successfully with associated string"
            " metadata."
        )
    }


@router.post("/search_text")
def search_text(request: SearchTextRequest):
    query_vector = embed(request.text)
    results = db.search(query_vector, algorithm="hnsw", metric="cosine", top_k=1)

    if not results:
        return {"message": "No vectors found matching request signature."}

    item, _score = results[0]

    matched_text = "No text stored for this record."
    if item.metadata and "text" in item.metadata:
        matched_text = item.metadata["text"]

    return {"id": str(item.id), "text": matched_text}


@router.post("/upload_pdf")
def upload_pdf(request: PDFRequest):
    chunks = ingest_pdf(request.path)
    return {"message": "PDF Indexed Successfully", "chunks": chunks}


@router.post("/upload_pdf_file")
async def upload_pdf_file(file: UploadFile = File(...)):
    # Strip any directory part so a crafted name cannot escape the temp folder.
    original_name = os.path.basename(file.filename or "")

    if not original_name.lower().endswith(".pdf"):
        raise HTTPException(
            status_code=400, detail="Only PDF files are allowed"
        )

    # A unique prefix stops two uploads with the same name from colliding.
    # The file lives in the system temp folder, so the reload watcher ignores it.
    temp_path = os.path.join(
        tempfile.gettempdir(),
        f"veradb_{uuid.uuid4().hex}_{original_name}",
    )

    with open(temp_path, "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)

    try:
        chunks_count = ingest_pdf(temp_path, source=original_name)
        return {
            "message": f"Successfully uploaded and indexed '{original_name}'",
            "chunks": chunks_count,
        }
    finally:
        if os.path.exists(temp_path):
            os.remove(temp_path)


@router.post("/ask")
def ask_pdf(request: QuestionRequest):
    query_vector = embed(request.question)

    try:
        results = db.search(
            query_vector=query_vector,
            algorithm=request.algorithm,
            metric=request.metric,
            top_k=request.top_k,
        )
    except ValueError as error:
        raise HTTPException(status_code=400, detail=str(error))

    context_chunks = []
    sources = []

    for item, score in results:
        if item.metadata and "text" in item.metadata:
            context_chunks.append(item.metadata["text"])
            sources.append({
                "id": str(item.id),
                "score": round(float(score), 4),
                "text": item.metadata["text"],
            })

    if not context_chunks:
        return {"message": "No matching documents found.", "sources": []}

    full_context = "\n\n".join(context_chunks)

    try:
        answer = ask_llm(request.question, full_context)
    except LLMConfigurationError as error:
        raise HTTPException(status_code=503, detail=str(error))
    except Exception as error:
        raise HTTPException(
            status_code=502,
            detail=f"LLM request failed: {error}",
        )

    return {"answer": answer, "sources": sources}


@router.get("/chunks")
def get_chunks():
    """Extracts all chunk texts and computes 2D coordinates for the graph map."""
    chunks = []

    if hasattr(db, "vectors") and db.vectors:
        # 1. Filter out valid items that have metadata with text
        valid_items = []
        for v in db.vectors:
            if (
                v
                and hasattr(v, "metadata")
                and v.metadata
                and "text" in v.metadata
            ):
                valid_items.append(v)

        # 2. Extract vectors for 2D spatial coordinate calculation
        coords = []
        vectors = [
            v.vector
            for v in valid_items
            if hasattr(v, "vector") and v.vector is not None
        ]

        if len(vectors) > 0:
            try:
                vec_matrix = np.array(vectors)
                if vec_matrix.ndim == 2 and vec_matrix.shape[1] >= 2:
                    # Deterministic projection to 2D
                    x_vals = np.dot(vec_matrix, vec_matrix[0])
                    y_vals = np.dot(vec_matrix, vec_matrix[-1])

                    # Scale coordinates between 15% and 85% for canvas placement
                    x_ptp = np.ptp(x_vals)
                    y_ptp = np.ptp(y_vals)
                    if x_ptp == 0:
                        x_ptp = 1.0
                    if y_ptp == 0:
                        y_ptp = 1.0

                    x_norm = ((x_vals - x_vals.min()) / x_ptp) * 70 + 15
                    y_norm = ((y_vals - y_vals.min()) / y_ptp) * 70 + 15
                    coords = list(zip(x_norm, y_norm))
            except Exception as error:
                print("PCA Calculation Error:", error)

        # 3. Build final output list
        for idx, item in enumerate(valid_items):
            x_pos, y_pos = coords[idx] if idx < len(coords) else (50, 50)
            item_id = (
                getattr(item, "id", None)
                or item.metadata.get("id")
                or f"chunk_{idx + 1}"
            )

            chunks.append({
                "id": str(item_id),
                "text": str(item.metadata["text"]),
                "source": item.metadata.get("source", "Uploaded PDF"),
                "x": round(float(x_pos), 1),
                "y": round(float(y_pos), 1),
            })

    return {"chunks": chunks}
