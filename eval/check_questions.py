"""Test setindeki cevaplarda geçen sayıların, gösterilen kaynak sayfalarda olup olmadığını kontrol eder."""
import csv
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

pages = {}
for line in (ROOT / "data" / "processed" / "pages.jsonl").open(encoding="utf-8"):
    p = json.loads(line)
    pages[(p["source"], p["page"])] = p["text"]


def numbers(text: str) -> set[str]:
    # "50.00", "50" ve "2,5" / "2.50" gibi yazımları aynı sayıya çevir
    return {f"{float(n.replace(',', '.')):g}" for n in re.findall(r"\d+(?:[.,]\d+)?", text)}


with (ROOT / "eval" / "questions.csv").open(encoding="utf-8-sig") as f:
    for row in csv.DictReader(f):
        if row["tur"] == "cevapsiz":
            continue
        docs = row["kaynak_belge"].split(";")
        page_nos = [int(x) for x in row["sayfa"].split(";")]
        source_text = " ".join(pages.get((d, n), "") for d in docs for n in page_nos)
        if not source_text:
            print(f"{row['id']}: kaynak sayfa bulunamadı ({row['kaynak_belge']} s.{row['sayfa']})")
            continue
        source_numbers = numbers(source_text)
        missing = sorted(numbers(row["beklenen_cevap"]) - source_numbers)
        if missing:
            print(f"{row['id']}: cevaptaki {missing} kaynak sayfa(lar)da geçmiyor")

print("Kontrol bitti.")