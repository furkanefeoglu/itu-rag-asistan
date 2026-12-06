"""Bulunan parçaları kullanarak Gemini'ye kaynaklı cevap ürettirir.

Ana model meşgulse (503) veya dakikalık limite takılırsa (429) önce kısa bir süre bekleyip
tekrar dener, yine olmazsa yedek modele (LLM_FALLBACK_MODEL) geçer.
"""
import sys
import threading
import time

from google import genai
from google.genai import errors, types

from itu_rag_asistan import config
from itu_rag_asistan.retrieve import search

SYSTEM_PROMPT = """Sen İstanbul Teknik Üniversitesi (İTÜ) öğrencilerine yönetmelikler hakkında yardım eden bir asistansın.
Kurallar:
1. Sadece verilen KAYNAKLAR'daki bilgiyi kullan. Kendi genel bilgini ekleme.
2. Her bilginin sonunda kaynağını köşeli parantezle belirt, ör. [1] veya [2][3].
3. Soru birden fazla parçadan oluşuyorsa her parçayı ayrı ayrı cevapla.
4. Bir şart veya koşul soruluyorsa kaynaktaki TÜM koşulları say (not ortalaması, kredi, süre, istisnalar).
5. Kaynaklar sorunun sadece bir kısmını cevaplıyorsa, bulduğun kısmı cevapla ve hangi kısmı bulamadığını açıkça belirt.
6. Kaynaklarda sorunun hiçbir kısmının cevabı yoksa sadece "Bu sorunun cevabını elimdeki yönetmeliklerde bulamadım." de ve tahmin yürütme.
7. Kısa, net ve Türkçe cevap ver."""

RETRYABLE = (429, 503)  # 429 = çok fazla istek, 503 = model meşgul
TRIES_PER_MODEL = 2


_client: genai.Client | None = None
_client_lock = threading.Lock()


def get_client() -> genai.Client:
    """Tek bir Gemini istemcisi oluşturup paylaşır.
    Kilit şart: paralel iş parçacıkları aynı anda ilk kez çağırırsa birden fazla istemci oluşur,
    fazladan olanlar çöpe atılınca bağlantılarını kapatır ve 'client has been closed' hatası çıkar."""
    global _client
    with _client_lock:
        if _client is None:
            _client = genai.Client(api_key=config.GEMINI_API_KEY)
    return _client


def format_context(chunks: list[dict]) -> str:
    return "\n\n".join(
        f"[{i}] ({c['source']}, s.{c['page']})\n{c['text']}"
        for i, c in enumerate(chunks, start=1)
    )


def generate(prompt: str) -> tuple[str, str]:
    """Önce ana modeli, olmazsa yedek modeli dener. (cevap, kullanılan model) döndürür."""
    models = [config.LLM_MODEL]
    if config.LLM_FALLBACK_MODEL and config.LLM_FALLBACK_MODEL != config.LLM_MODEL:
        models.append(config.LLM_FALLBACK_MODEL)

    last_error = None
    for model in models:
        for attempt in range(TRIES_PER_MODEL):
            try:
                response = get_client().models.generate_content(
                    model=model,
                    contents=prompt,
                    config=types.GenerateContentConfig(
                        system_instruction=SYSTEM_PROMPT,
                        temperature=0.1,  # düşük sıcaklık = daha tutarlı, daha az yaratıcı cevap
                    ),
                )
                return response.text, model
            except errors.APIError as e:
                last_error = e
                if e.code not in RETRYABLE:
                    raise  # ör. 400/404: yanlış istek veya model adı, yedek model de çözmez
                if "per day" in str(e):
                    break  # günlük kota bitti, bu modeli beklemenin anlamı yok -> yedeğe geç
                if attempt < TRIES_PER_MODEL - 1:
                    time.sleep(3)
        print(f"   {model} kullanılamadı ({last_error.code}), sıradaki modele geçiliyor...", file=sys.stderr)
    raise last_error


def answer(question: str, top_k: int = 8, mode: str | None = None) -> dict:
    t0 = time.perf_counter()
    chunks = search(question, top_k=top_k, mode=mode)
    t1 = time.perf_counter()
    prompt = f"KAYNAKLAR:\n\n{format_context(chunks)}\n\nSORU: {question}"
    text, model = generate(prompt)
    t2 = time.perf_counter()
    return {
        "question": question, "answer": text, "sources": chunks, "model": model,
        "retrieval_ms": int((t1 - t0) * 1000), "generation_ms": int((t2 - t1) * 1000),
    }


if __name__ == "__main__":
    question = " ".join(sys.argv[1:]) or "Staj kaç iş günü olmalı?"
    result = answer(question)
    print(f"Soru: {question}\n\n{result['answer']}\n\nModel: {result['model']}\nKaynaklar:")
    for i, c in enumerate(result["sources"], start=1):
        print(f"  [{i}] {c['source']} s.{c['page']}  (skor {c['score']:.3f})")
