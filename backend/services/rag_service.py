from itertools import count

from backend.database.vector_db import VectorDB
from backend.models.vector_item import VectorItem
from backend.services.chunking_service import chunk_text
from backend.services.embedding_services import embed
from backend.services.pdf_service import extract_text

# Instantiate or use vector database instance
db = VectorDB()

# Chunk ids come from a running counter, so deleting a chunk never causes a
# later upload to reuse an id that is still in the database.
_chunk_counter = count(1)


def ingest_pdf(pdf_path: str, source: str | None = None):
    text = extract_text(pdf_path)
    chunks = chunk_text(text)
    source_name = source or pdf_path

    for chunk in chunks:
        vector = embed(chunk)

        item = VectorItem(
            id=f"chunk_{next(_chunk_counter)}",
            vector=vector,
            metadata={"text": chunk, "source": source_name},
        )
        db.insert(item)

    return len(chunks)
