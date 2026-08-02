import os
from google import genai
from dotenv import load_dotenv

load_dotenv()

# Initializes the client using GEMINI_API_KEY from your .env
client = genai.Client()

def ask_llm(question: str, context: str) -> str:
    prompt = f"""
Context:
{context}

Question:
{question}

Answer only using the provided context. If not found, state that you don't know.
"""
    response = client.models.generate_content(
        model="gemini-2.5-flash",
        contents=prompt,
    )
    return response.text.strip()