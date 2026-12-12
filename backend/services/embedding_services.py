from sentence_transformers import SentenceTransformer

MODEL_NAME = "all-MiniLM-L6-v2"

# Prefer the local cache so a normal start makes no network call. Download only
# when the model is not cached yet.
try:
    model = SentenceTransformer(MODEL_NAME, local_files_only=True)
except Exception:
    model = SentenceTransformer(MODEL_NAME)


def embed(text: str) -> list[float]:
    """
    Transforms a natural language string input into a high-dimensional mathematical
    dense vector array containing 384 feature coordinates.
    """
    # Generate the numpy array embeddings and transform directly into a standard list of floats
    return model.encode(text).tolist()
