"""İTÜ Yönetmelik Asistanı REST API'si.

Çalıştırma:
  uv run uvicorn itu_rag_asistan.api:app --reload
Dokümantasyon (deneme ekranı): http://localhost:8000/docs
"""
import time
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from google.genai import errors
from pydantic import BaseModel, Field

from itu_rag_asistan import config
from itu_rag_asistan.generate import answer
from itu_rag_asistan.retrieve import get_client, search


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Embedding modeli ve BM25 indeksi ilk istekte değil, sunucu açılırken yüklensin
    search("ısınma", top_k=1)
    yield


app = FastAPI(
    title="İTÜ Yönetmelik Asistanı",
    description="İTÜ lisans yönetmelikleri üzerinde kaynak gösteren Türkçe soru-cevap (RAG).",
    version="0.1.0",
    lifespan=lifespan,
)


class AskRequest(BaseModel):
    question: str = Field(min_length=3, max_length=500, examples=["Staj kaç iş günü olmalı?"])
    top_k: int = Field(default=8, ge=1, le=20)


class Source(BaseModel):
    source: str
    page: int
    page_end: int
    score: float
    text: str


class AskResponse(BaseModel):
    answer: str
    model: str
    sources: list[Source]
    latency_ms: int


@app.get("/health")
def health() -> dict:
    """Servis ve Qdrant ayakta mı?"""
    try:
        count = get_client().count(config.COLLECTION).count
    except Exception as e:  # Qdrant kapalıysa 503 dön
        raise HTTPException(status_code=503, detail=f"Qdrant'a ulaşılamıyor: {e}")
    return {"status": "ok", "chunks": count, "llm": config.LLM_MODEL, "search": config.SEARCH_MODE}


@app.post("/ask", response_model=AskResponse)
def ask(req: AskRequest) -> AskResponse:
    """Soruyu cevaplar ve kullanılan kaynakları döndürür."""
    start = time.perf_counter()
    try:
        result = answer(req.question, top_k=req.top_k)
    except errors.APIError as e:
        raise HTTPException(status_code=503, detail=f"Dil modeli şu anda kullanılamıyor ({e.code}).")
    return AskResponse(
        answer=result["answer"],
        model=result["model"],
        sources=[
            Source(
                source=c["source"],
                page=c["page"],
                page_end=c.get("page_end", c["page"]),
                score=c["score"],
                text=c["text"],
            )
            for c in result["sources"]
        ],
        latency_ms=int((time.perf_counter() - start) * 1000),
    )
