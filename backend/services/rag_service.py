from backend.database.vector_db import VectorDB
from backend.models.vector_item import VectorItem
from backend.services.chunking_service import chunk_text
from backend.services.embedding_services import embed
from backend.services.pdf_service import extract_text

# Instantiate or use vector database instance
db = VectorDB()


def ingest_pdf(pdf_path: str):
    text = extract_text(pdf_path)
    chunks = chunk_text(text)

    for i, chunk in enumerate(chunks):
        vector = embed(chunk)

        item = VectorItem(
            id=f"chunk_{len(db.vectors) + 1}",
            vector=vector,
            metadata={"text": chunk, "source": pdf_path},
        )
        db.insert(item)

    return len(chunks)