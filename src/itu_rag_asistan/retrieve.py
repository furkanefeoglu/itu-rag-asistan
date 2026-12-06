"""Bir soru için en ilgili parçaları getirir.

Üç arama modu var:
  vector : bge-m3 embedding ile anlamsal arama (Qdrant)
  bm25   : kelime eşleşmesine dayalı klasik arama (chunks.jsonl üzerinden, bellekte)
  hybrid : ikisinin sonuçlarını Reciprocal Rank Fusion (RRF) ile birleştirir
  rerank : hybrid'in ilk RERANK_CANDIDATES adayını cross-encoder (bge-reranker-v2-m3) ile yeniden sıralar

Kullanım:
  uv run python -m itu_rag_asistan.retrieve --mode hybrid "P2 kuru yeterlik sinavi"
"""
import argparse
import json
import math
import re
from collections import Counter
from functools import lru_cache
from pathlib import Path

from qdrant_client import QdrantClient

from itu_rag_asistan import config
from itu_rag_asistan.embeddings import embed

ROOT = Path(__file__).resolve().parents[2]
CHUNKS_FILE = ROOT / "data" / "processed" / "chunks.jsonl"

CANDIDATES = 30  # her yöntemden RRF'ye girecek aday sayısı
RRF_K = 60       # RRF sabiti: büyük değer = sıralamadaki farklar daha yumuşak etkiler
STEM_LEN = 5     # Türkçe için basit kök bulma: kelimenin ilk 5 harfi
RERANK_CANDIDATES = 20  # reranker'a gidecek aday sayısı (fazlası CPU'da yavaşlatır)

# Türkçe karakterleri ASCII'ye indir: "başvurusu" ve "basvurusu" aynı kelime olsun
TR_FOLD = str.maketrans("çğıöşüâîûÇĞIİÖŞÜ", "cgiosuaiucgiiosu")
STOPWORDS = {
    "ve", "veya", "ile", "bir", "bu", "su", "da", "de", "mi", "mu", "ki", "icin",
    "olan", "olarak", "kac", "ne", "nedir", "nasil", "hangi", "en", "ise", "gibi",
}


def tokenize(text: str) -> list[str]:
    """Küçük harf + ASCII'ye indirme + ilk 5 harf kökü. 'Başvurularında' -> 'basvu'."""
    text = text.replace("İ", "i").replace("I", "ı").lower().translate(TR_FOLD)
    words = re.findall(r"[a-z0-9]+", text)
    return [w[:STEM_LEN] for w in words if w not in STOPWORDS]


class BM25:
    """Okapi BM25. Bir kelime parçada ne kadar sık ve tüm belgelerde ne kadar nadirse puan o kadar yüksek."""

    def __init__(self, docs: list[list[str]], k1: float = 1.5, b: float = 0.75):
        self.k1, self.b = k1, b
        self.tfs = [Counter(d) for d in docs]
        self.lengths = [len(d) for d in docs]
        self.avg_len = sum(self.lengths) / len(docs)
        df = Counter(word for d in docs for word in set(d))
        n = len(docs)
        self.idf = {w: math.log(1 + (n - f + 0.5) / (f + 0.5)) for w, f in df.items()}

    def scores(self, query: list[str]) -> list[float]:
        result = []
        for tf, length in zip(self.tfs, self.lengths):
            s = 0.0
            for w in query:
                if w in tf:
                    f = tf[w]
                    s += self.idf[w] * f * (self.k1 + 1) / (f + self.k1 * (1 - self.b + self.b * length / self.avg_len))
            result.append(s)
        return result


@lru_cache(maxsize=1)
def load_bm25() -> tuple[list[dict], BM25]:
    chunks = [json.loads(line) for line in CHUNKS_FILE.open(encoding="utf-8")]
    return chunks, BM25([tokenize(c["text"]) for c in chunks])


@lru_cache(maxsize=1)
def get_reranker():
    """Cross-encoder: soru ve parçayı BİRLİKTE okuyup ilgi puanı verir.
    Embedding'den (ikisini ayrı ayrı vektöre çevirme) daha isabetli ama çok daha yavaş,
    bu yüzden sadece ilk adaylara uygulanır."""
    from sentence_transformers import CrossEncoder

    return CrossEncoder(config.RERANK_MODEL, max_length=512)


def rerank(query: str, candidates: list[dict], top_k: int) -> list[dict]:
    scores = get_reranker().predict([(query, c["text"]) for c in candidates])
    ranked = sorted(zip(candidates, scores), key=lambda x: x[1], reverse=True)[:top_k]
    return [{**c, "score": float(s)} for c, s in ranked]


@lru_cache(maxsize=1)
def get_client() -> QdrantClient:
    return QdrantClient(url=config.QDRANT_URL)


def vector_search(query: str, limit: int) -> list[dict]:
    vector = embed([query])[0]
    hits = get_client().query_points(config.COLLECTION, query=vector.tolist(), limit=limit).points
    return [{"score": h.score, **h.payload} for h in hits]


def bm25_search(query: str, limit: int) -> list[dict]:
    chunks, bm25 = load_bm25()
    scores = bm25.scores(tokenize(query))
    best = sorted(range(len(chunks)), key=lambda i: scores[i], reverse=True)[:limit]
    return [{"score": scores[i], **chunks[i]} for i in best if scores[i] > 0]


def rrf(result_lists: list[list[dict]], top_k: int) -> list[dict]:
    """Reciprocal Rank Fusion: her listede r. sırada olan parçaya 1/(RRF_K + r) puan ekle.
    Puanlar değil sadece sıralar kullanıldığı için farklı ölçekteki skorları birleştirmek kolay."""
    fused, by_id = {}, {}
    for results in result_lists:
        for rank, chunk in enumerate(results, start=1):
            fused[chunk["id"]] = fused.get(chunk["id"], 0.0) + 1 / (RRF_K + rank)
            by_id.setdefault(chunk["id"], chunk)
    best = sorted(fused, key=fused.get, reverse=True)[:top_k]
    return [{**by_id[i], "score": fused[i]} for i in best]


def search(query: str, top_k: int = 8, mode: str | None = None) -> list[dict]:
    mode = mode or config.SEARCH_MODE
    if mode == "vector":
        return vector_search(query, top_k)
    if mode == "bm25":
        return bm25_search(query, top_k)
    if mode == "hybrid":
        return rrf([vector_search(query, CANDIDATES), bm25_search(query, CANDIDATES)], top_k)
    if mode == "rerank":
        candidates = rrf([vector_search(query, CANDIDATES), bm25_search(query, CANDIDATES)], RERANK_CANDIDATES)
        return rerank(query, candidates, top_k)
    raise ValueError(f"Bilinmeyen arama modu: {mode}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("query", nargs="*", default=["Staj kaç iş günü olmalı?"])
    parser.add_argument("--mode", choices=["vector", "bm25", "hybrid", "rerank"], default=None)
    parser.add_argument("--top-k", type=int, default=8)
    args = parser.parse_args()
    query = " ".join(args.query)
    print(f"Soru: {query}  (mod: {args.mode or config.SEARCH_MODE})\n")
    for r in search(query, top_k=args.top_k, mode=args.mode):
        end = r.get("page_end", r["page"])
        pages = f"s.{r['page']}" if end == r["page"] else f"s.{r['page']}-{end}"
        print(f"[{r['score']:.3f}] {r['source']} {pages}  ({r['id']})")
        print("   ", r["text"][:200].replace("\n", " "), "\n")
