"""pages.jsonl'deki sayfaları örtüşen parçalara böler ve chunks.jsonl'e yazar."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PAGES_FILE = ROOT / "data" / "processed" / "pages.jsonl"
OUT_FILE = ROOT / "data" / "processed" / "chunks.jsonl"

CHUNK_SIZE = 1500  # karakter
OVERLAP = 200      # karakter


def split_text(text: str, size: int = CHUNK_SIZE, overlap: int = OVERLAP) -> list[str]:
    """Metni satır sınırlarından bölerek yaklaşık `size` karakterlik parçalar üretir."""
    chunks, current = [], ""
    for line in text.split("\n"):
        if current and len(current) + len(line) + 1 > size:
            chunks.append(current)
            current = current[-overlap:]  # sonunu bir sonraki parçaya taşı
        current = f"{current}\n{line}" if current else line
    if current:
        chunks.append(current)
    return chunks


def main() -> None:
    pages = [json.loads(line) for line in PAGES_FILE.open(encoding="utf-8")]
    chunks = []
    for p in pages:
        for i, text in enumerate(split_text(p["text"])):
            chunks.append({
                "id": f"{p['source']}-p{p['page']}-c{i}",
                "source": p["source"],
                "page": p["page"],
                "text": text,
            })

    with OUT_FILE.open("w", encoding="utf-8") as f:
        for c in chunks:
            f.write(json.dumps(c, ensure_ascii=False) + "\n")

    lengths = [len(c["text"]) for c in chunks]
    print(f"{len(pages)} sayfa -> {len(chunks)} parça")
    print(f"Uzunluk: ort {sum(lengths) // len(lengths)}, min {min(lengths)}, maks {max(lengths)}")


if __name__ == "__main__":
    main()