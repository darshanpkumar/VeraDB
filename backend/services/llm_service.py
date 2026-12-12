import os

from dotenv import load_dotenv
from google import genai

# Load variables from local .env file
load_dotenv()


class LLMConfigurationError(RuntimeError):
    """Raised when the Gemini client cannot be created."""


_client = None


def get_client():
    """Create the Gemini client on first use, with a clear error when the key is missing."""
    global _client

    if _client is not None:
        return _client

    api_key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")

    if not api_key:
        raise LLMConfigurationError(
            "GEMINI_API_KEY is not set. Add it to your .env file and restart the server."
        )

    try:
        _client = genai.Client(api_key=api_key)
    except Exception as error:
        raise LLMConfigurationError(
            f"Could not create the Gemini client: {error}"
        )

    return _client


def ask_llm(question: str, context: str) -> str:
    client = get_client()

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

    text = response.text

    if not text:
        return "The model returned an empty response. Please try again."

    return text.strip()
