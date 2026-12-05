"""chunks.jsonl'deki parçaları embedding'e çevirip Qdrant'a yükler."""
import json
from pathlib import Path

from qdrant_client import QdrantClient
from qdrant_client.models import Distance, PointStruct, VectorParams

from itu_rag_asistan import config
from itu_rag_asistan.embeddings import embed

ROOT = Path(__file__).resolve().parents[2]
CHUNKS_FILE = ROOT / "data" / "processed" / "chunks.jsonl"


def main() -> None:
    chunks = [json.loads(line) for line in CHUNKS_FILE.open(encoding="utf-8")]
    print(f"{len(chunks)} parça embedding'e çevriliyor...")
    vectors = embed([c["text"] for c in chunks])

    client = QdrantClient(url=config.QDRANT_URL)
    if client.collection_exists(config.COLLECTION):
        client.delete_collection(config.COLLECTION)  # her çalıştırmada sıfırdan kur
    client.create_collection(
        config.COLLECTION,
        vectors_config=VectorParams(size=vectors.shape[1], distance=Distance.COSINE),
    )
    client.upsert(
        config.COLLECTION,
        points=[
            PointStruct(id=i, vector=v.tolist(), payload=c)
            for i, (c, v) in enumerate(zip(chunks, vectors))
        ],
    )
    print(f"{client.count(config.COLLECTION).count} parça Qdrant'a yüklendi.")


if __name__ == "__main__":
    main()