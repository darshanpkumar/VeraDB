from pydantic import BaseModel


class QuestionRequest(BaseModel):
    question: str
    algorithm: str = "brute_force"
    metric: str = "cosine"
    top_k: int = 5
