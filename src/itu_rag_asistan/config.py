import os
from dotenv import load_dotenv

load_dotenv()

GEMINI_API_KEY = os.environ["GEMINI_API_KEY"]
LLM_MODEL = os.getenv("LLM_MODEL", "gemini-flash-latest")
QDRANT_URL = os.getenv("QDRANT_URL", "http://localhost:6333")