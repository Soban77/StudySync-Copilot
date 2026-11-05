import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

SERVICE_API_KEY = os.getenv("AI_SERVICE_API_KEY", "")
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "")
GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")
CHROMA_DIRECTORY = Path(os.getenv("CHROMA_DIRECTORY", "./chroma_data"))


def validate_configuration() -> None:
    if len(SERVICE_API_KEY) < 16:
        raise RuntimeError("AI_SERVICE_API_KEY must be configured with at least 16 characters")
