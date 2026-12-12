import uvicorn
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from backend.routes.vector_routes import router as vector_router

app = FastAPI(title="VeraDB API", version="2.0")

# 🔓 Enable CORS so React (localhost:5173) can communicate with FastAPI (127.0.0.1:8000)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Allows requests from Vite/React frontend
    allow_credentials=True,
    allow_methods=["*"],  # Allows GET, POST, OPTIONS, DELETE
    allow_headers=["*"],
)

app.include_router(vector_router)


if __name__ == "__main__":
    uvicorn.run("backend.app:app", host="127.0.0.1", port=8000, reload=True)
