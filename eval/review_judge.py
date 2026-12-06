"""LLM hakeminin kararlarını elle kontrol etmek için: rastgele N soruyu gösterir, senin kararını sorar.

Sonunda hakemle ne kadar aynı fikirde olduğunu (uyum oranı) yazar ve
eval/results/review_<sonuç dosyası>.json olarak kaydeder.

Kullanım:
  uv run python eval/review_judge.py eval/results/20261206_1305_hybrid_k8.json --n 20
"""
import argparse
import csv
import json
import random
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
QUESTIONS_FILE = ROOT / "eval" / "questions.csv"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("result_file", type=Path)
    parser.add_argument("--n", type=int, default=20)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    data = json.loads(args.result_file.read_text(encoding="utf-8"))
    with QUESTIONS_FILE.open(encoding="utf-8-sig") as f:
        expected = {r["id"]: r["beklenen_cevap"] for r in csv.DictReader(f)}

    random.seed(args.seed)
    sample = random.sample(data["results"], min(args.n, len(data["results"])))
    reviews = []
    for i, r in enumerate(sample, start=1):
        print("\n" + "=" * 80)
        print(f"[{i}/{len(sample)}] {r['id']} ({r['tur']})")
        print(f"SORU:     {r['soru']}")
        print(f"BEKLENEN: {expected.get(r['id'], '?')}")
        print(f"CEVAP:\n{r['answer']}")
        print(f"\nHAKEM:    {'DOGRU' if r['dogru'] else 'YANLIS'} - {r['gerekce']}")
        while (mine := input("Senin kararın? (d = doğru, y = yanlış): ").strip().lower()) not in ("d", "y"):
            pass
        reviews.append({"id": r["id"], "hakem": r["dogru"], "insan": mine == "d"})

    agree = sum(x["hakem"] == x["insan"] for x in reviews)
    print(f"\nUyum: {agree}/{len(reviews)} ({agree / len(reviews):.0%})")
    for x in reviews:
        if x["hakem"] != x["insan"]:
            print(f"  Farklı: {x['id']}  hakem={'D' if x['hakem'] else 'Y'}  sen={'D' if x['insan'] else 'Y'}")

    out = args.result_file.with_name(f"review_{args.result_file.stem}.json")
    out.write_text(json.dumps({"agreement": agree / len(reviews), "reviews": reviews}, ensure_ascii=False, indent=2),
                   encoding="utf-8")
    print(f"Kaydedildi: {out}")


if __name__ == "__main__":
    main()
