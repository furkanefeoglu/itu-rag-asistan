import os
from dotenv import load_dotenv

load_dotenv()

GEMINI_API_KEY = os.environ["GEMINI_API_KEY"]
LLM_MODEL = os.getenv("LLM_MODEL", "gemini-flash-latest")
QDRANT_URL = os.getenv("QDRANT_URL", "http://localhost:6333")
EMBED_MODEL = os.getenv("EMBED_MODEL", "BAAI/bge-m3")
COLLECTION = os.getenv("COLLECTION", "itu_mevzuat")