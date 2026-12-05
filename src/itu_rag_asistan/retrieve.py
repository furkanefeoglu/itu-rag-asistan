"""Bir soru için Qdrant'tan en ilgili parçaları getirir."""
import sys

from qdrant_client import QdrantClient

from itu_rag_asistan import config
from itu_rag_asistan.embeddings import embed


def search(query: str, top_k: int = 5) -> list[dict]:
    client = QdrantClient(url=config.QDRANT_URL)
    vector = embed([query])[0]
    hits = client.query_points(config.COLLECTION, query=vector.tolist(), limit=top_k).points
    return [{"score": h.score, **h.payload} for h in hits]


if __name__ == "__main__":
    query = " ".join(sys.argv[1:]) or "Staj kaç iş günü olmalı?"
    print(f"Soru: {query}\n")
    for r in search(query):
        print(f"[{r['score']:.3f}] {r['source']} s.{r['page']}")
        print("   ", r["text"][:200].replace("\n", " "), "\n")