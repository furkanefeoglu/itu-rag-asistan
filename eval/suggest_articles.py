"""Test setinde henüz hiç sorusu olmayan maddelerden rastgele örnek gösterir.

Yeni soru yazarken sadece "aklına gelen" konulardan değil, belgelerin tamamından
soru çıkmasını sağlar (sistemin iyi bildiği konulara doğru kayma olmasın).

Kullanım:
  uv run python eval/suggest_articles.py --n 15 --seed 1
"""
import argparse
import csv
import json
import random
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CHUNKS_FILE = ROOT / "data" / "processed" / "chunks.jsonl"
QUESTIONS_FILE = ROOT / "eval" / "questions.csv"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--n", type=int, default=15, help="Kaç madde önerilsin")
    parser.add_argument("--seed", type=int, default=1, help="Aynı seed = aynı öneriler")
    parser.add_argument("--min-len", type=int, default=300, help="Bundan kısa maddeleri atla (Amaç, Yürürlük...)")
    args = parser.parse_args()

    with QUESTIONS_FILE.open(encoding="utf-8-sig") as f:
        covered = set()
        for row in csv.DictReader(f):
            if row["tur"] == "cevapsiz":
                continue
            for doc in row["kaynak_belge"].split(";"):
                for page in row["sayfa"].split(";"):
                    covered.add((doc, int(page)))

    chunks = [json.loads(line) for line in CHUNKS_FILE.open(encoding="utf-8")]
    candidates = [
        c for c in chunks
        if len(c["text"]) >= args.min_len
        and not any((c["source"], p) in covered for p in range(c["page"], c.get("page_end", c["page"]) + 1))
    ]
    print(f"{len(chunks)} parçanın {len(candidates)} tanesi test setinde hiç geçmiyor.\n")

    random.seed(args.seed)
    for c in random.sample(candidates, min(args.n, len(candidates))):
        end = c.get("page_end", c["page"])
        pages = f"{c['page']}" if end == c["page"] else f"{c['page']}-{end}"
        header, _, body = c["text"].partition("\n")
        print(f"=== {c['source']} s.{pages}  |  {header}")
        print(body[:400].replace("\n", " "), "...\n")


if __name__ == "__main__":
    main()
