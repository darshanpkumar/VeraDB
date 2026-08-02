import os
import shutil
from fastapi import APIRouter, File, HTTPException, UploadFile

from backend.database.vector_db import VectorDB
from backend.models.vector_item import VectorItem
from backend.schemas.pdf_schema import PDFRequest
from backend.schemas.question_schema import QuestionRequest
from backend.schemas.search_text_schema import SearchTextRequest
from backend.schemas.text_schema import TextRequest
from backend.schemas.vector_schema import SearchRequest, VectorRequest
from backend.services.embedding_services import embed
from backend.services.llm_service import ask_llm
from backend.services.rag_service import ingest_pdf

router = APIRouter()

# Global database instance that stays alive with the server
db = VectorDB()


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


# 🆕 DYNAMIC FILE UPLOAD ENDPOINT FOR FRONTEND (Using ingest_pdf)
@router.post("/upload_pdf_file")
async def upload_pdf_file(file: UploadFile = File(...)):
    if not file.filename.endswith(".pdf"):
        raise HTTPException(
            status_code=400, detail="Only PDF files are allowed"
        )

    temp_path = f"backend/temp_{file.filename}"
    with open(temp_path, "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)

    try:
        # Ingest, chunk, embed, and index directly via rag_service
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
    result = db.search(query_vector, algorithm="hnsw")

    if not result:
        return {"message": "No matching documents found."}

    context_chunks = []
    all_stored_items = getattr(db, "vectors", [result])

    for item in all_stored_items[:5]:
        if (
            item
            and hasattr(item, "metadata")
            and item.metadata
            and "text" in item.metadata
        ):
            context_chunks.append(item.metadata["text"])

    full_context = "\n\n".join(context_chunks)
    answer = ask_llm(request.question, full_context)

    return {"answer": answer}