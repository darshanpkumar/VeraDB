import os
import shutil
from fastapi import APIRouter, File, HTTPException, UploadFile
import numpy as np

from backend.models.vector_item import VectorItem
from backend.schemas.pdf_schema import PDFRequest
from backend.schemas.question_schema import QuestionRequest
from backend.schemas.search_text_schema import SearchTextRequest
from backend.schemas.text_schema import TextRequest
from backend.schemas.vector_schema import SearchRequest, VectorRequest
from backend.services.embedding_services import embed
from backend.services.llm_service import ask_llm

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
    results = db.search(query_vector=request.query, algorithm=request.algorithm)

    response = []
    if isinstance(results, list):
        for res in results:
            if isinstance(res, tuple):
                item, score = res[0], res[1]
            else:
                item, score = res, 0.0

            response.append({"id": item.id, "score": score})
    elif results is not None:
        response.append({"id": results.id, "score": 0.0})

    return response


@router.get("/stats")
def stats():
    """Retrieve live health metrics, index statuses, and internal entry point profiles."""
    return db.get_statistics()


@router.delete("/delete/{vector_id}")
def delete_vector(vector_id: int):
    """Remove a vector point permanently across active in-memory collections."""
    db.vectors = [v for v in db.vectors if v.id != vector_id]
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
    result = db.search(query_vector, algorithm="hnsw")

    if not result:
        return {"message": "No vectors found matching request signature."}

    top_match = result[0] if isinstance(result, list) else result
    item = top_match[0] if isinstance(top_match, tuple) else top_match

    matched_text = "No text stored for this record."
    if item.metadata and "text" in item.metadata:
        matched_text = item.metadata["text"]

    return {"id": item.id, "text": matched_text}


@router.post("/upload_pdf")
def upload_pdf(request: PDFRequest):
    chunks = ingest_pdf(request.path)
    return {"message": "PDF Indexed Successfully", "chunks": chunks}


@router.post("/upload_pdf_file")
async def upload_pdf_file(file: UploadFile = File(...)):
    if not file.filename.endswith(".pdf"):
        raise HTTPException(
            status_code=400, detail="Only PDF files are allowed"
        )

    # Save temporary file safely
    temp_path = f"temp_{file.filename}"
    with open(temp_path, "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)

    try:
        chunks_count = ingest_pdf(temp_path)
        return {
            "message": f"Successfully uploaded and indexed '{file.filename}'",
            "chunks": chunks_count,
        }
    finally:
        if os.path.exists(temp_path):
            os.remove(temp_path)


@router.post("/ask")
def ask_pdf(request: QuestionRequest):
    query_vector = embed(request.question)
    results = db.search_top_k(query_vector, top_k=request.top_k)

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
    answer = ask_llm(request.question, full_context)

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
                    x_vals = np.dot(
                        vec_matrix,
                        (
                            vec_matrix[0]
                            if len(vec_matrix) > 0
                            else np.ones(vec_matrix.shape[1])
                        ),
                    )
                    y_vals = np.dot(
                        vec_matrix,
                        (
                            vec_matrix[-1]
                            if len(vec_matrix) > 0
                            else np.ones(vec_matrix.shape[1])
                        ),
                    )

                    # Scale coordinates between 15% and 85% for canvas placement
                    x_ptp = x_vals.ptp() if x_vals.ptp() > 0 else 1.0
                    y_ptp = y_vals.ptp() if y_vals.ptp() > 0 else 1.0

                    x_norm = ((x_vals - x_vals.min()) / x_ptp) * 70 + 15
                    y_norm = ((y_vals - y_vals.min()) / y_ptp) * 70 + 15
                    coords = list(zip(x_norm, y_norm))
            except Exception as e:
                print("PCA Calculation Error:", e)

        # 3. Build final output list
        for idx, item in enumerate(valid_items):
            x_pos, y_pos = coords[idx] if idx < len(coords) else (50, 50)
            item_id = (
                getattr(item, "id", None)
                or item.metadata.get("id")
                or f"chunk_{idx+1}"
            )

            chunks.append({
                "id": str(item_id),
                "text": str(item.metadata["text"]),
                "source": item.metadata.get("source", "Uploaded PDF"),
                "x": round(float(x_pos), 1),
                "y": round(float(y_pos), 1),
            })

    return {"chunks": chunks}