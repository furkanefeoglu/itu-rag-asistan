"""API anahtarının erişebildiği ve metin üretebilen Gemini modellerini listeler."""
from google import genai

from itu_rag_asistan import config

client = genai.Client(api_key=config.GEMINI_API_KEY)
for m in client.models.list():
    if "generateContent" in (m.supported_actions or []):
        print(m.name.removeprefix("models/"))
