import os
from google import genai
from dotenv import load_dotenv

# Load variables from local .env file
load_dotenv()

# Initialize the Gemini client using GEMINI_API_KEY from environment
client = genai.Client()

def ask_llm(question: str, context: str) -> str:
    prompt = f"""
You are an AI document assistant.

Answer the question in a complete, polite, and natural sentence using ONLY the information in the context below. Do not output just a single word or short phrase.

Context:
{context}

Question:
{question}

Answer:
"""
    response = client.models.generate_content(
        model="gemini-2.5-flash",
        contents=prompt,
    )
    return response.text.strip()