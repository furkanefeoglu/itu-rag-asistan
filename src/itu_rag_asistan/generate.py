"""Bulunan parçaları kullanarak Gemini'ye kaynaklı cevap ürettirir."""
import sys
from functools import lru_cache

from google import genai
from google.genai import types

from itu_rag_asistan import config
from itu_rag_asistan.retrieve import search

SYSTEM_PROMPT = """Sen İstanbul Teknik Üniversitesi (İTÜ) öğrencilerine yönetmelikler hakkında yardım eden bir asistansın.
Kurallar:
1. Sadece verilen KAYNAKLAR'daki bilgiyi kullan. Kendi genel bilgini ekleme.
2. Her bilginin sonunda kaynağını köşeli parantezle belirt, ör. [1] veya [2][3].
3. Kaynaklarda cevap yoksa "Bu sorunun cevabını elimdeki yönetmeliklerde bulamadım." de ve tahmin yürütme.
4. Kısa, net ve Türkçe cevap ver."""


@lru_cache(maxsize=1)
def get_client() -> genai.Client:
    return genai.Client(api_key=config.GEMINI_API_KEY)


def format_context(chunks: list[dict]) -> str:
    return "\n\n".join(
        f"[{i}] ({c['source']}, s.{c['page']})\n{c['text']}"
        for i, c in enumerate(chunks, start=1)
    )


def answer(question: str, top_k: int = 5) -> dict:
    chunks = search(question, top_k=top_k)
    prompt = f"KAYNAKLAR:\n\n{format_context(chunks)}\n\nSORU: {question}"
    response = get_client().models.generate_content(
        model=config.LLM_MODEL,
        contents=prompt,
        config=types.GenerateContentConfig(
            system_instruction=SYSTEM_PROMPT,
            temperature=0.1,  # düşük sıcaklık = daha tutarlı, daha az yaratıcı cevap
        ),
    )
    return {"question": question, "answer": response.text, "sources": chunks}


if __name__ == "__main__":
    question = " ".join(sys.argv[1:]) or "Staj kaç iş günü olmalı?"
    result = answer(question)
    print(f"Soru: {question}\n\n{result['answer']}\n\nKaynaklar:")
    for i, c in enumerate(result["sources"], start=1):
        print(f"  [{i}] {c['source']} s.{c['page']}  (benzerlik {c['score']:.2f})")