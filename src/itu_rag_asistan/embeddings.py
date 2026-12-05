"""Metinleri vektöre çevirir. Model bir kez yüklenip tekrar kullanılır."""
from functools import lru_cache

from sentence_transformers import SentenceTransformer

from itu_rag_asistan import config


@lru_cache(maxsize=1)
def get_model() -> SentenceTransformer:
    return SentenceTransformer(config.EMBED_MODEL)


def embed(texts: list[str]):
    return get_model().encode(
        texts,
        normalize_embeddings=True,  # kosinüs benzerliği için vektörleri birim uzunluğa getir
        batch_size=16,
        show_progress_bar=len(texts) > 1,
    )