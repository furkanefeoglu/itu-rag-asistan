import os
from dotenv import load_dotenv

load_dotenv()

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "")  # testlerde (CI) anahtar olmadan import edilebilsin
LLM_MODEL = os.getenv("LLM_MODEL", "gemini-flash-latest")
JUDGE_MODEL = os.getenv("JUDGE_MODEL", "gemini-3.7-flash")  # değerlendirmede hakem; cevap modelinden farklı
LLM_FALLBACK_MODEL = os.getenv("LLM_FALLBACK_MODEL", "gemini-3.5-flash-lite")  # ana model meşgulse
QDRANT_URL = os.getenv("QDRANT_URL", "http://localhost:6333")
EMBED_MODEL = os.getenv("EMBED_MODEL", "BAAI/bge-m3")
COLLECTION = os.getenv("COLLECTION", "itu_mevzuat")
SEARCH_MODE = os.getenv("SEARCH_MODE", "hybrid")  # vector | bm25 | hybrid | rerank
RERANK_MODEL = os.getenv("RERANK_MODEL", "BAAI/bge-reranker-v2-m3")
RERANK_CANDIDATES = int(os.getenv("RERANK_CANDIDATES", "20"))  # reranker'a gidecek aday sayısı
RERANK_MAX_LEN = int(os.getenv("RERANK_MAX_LEN", "512"))       # parça başına okunacak en fazla token
