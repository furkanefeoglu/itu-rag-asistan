"""Belgelerde bir ifadeyi arar ve geçtiği yerleri bağlamıyla gösterir."""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
query = " ".join(sys.argv[1:]).lower()

for line in (ROOT / "data" / "processed" / "pages.jsonl").open(encoding="utf-8"):
    p = json.loads(line)
    text = p["text"].replace("\n", " ")
    idx = text.lower().find(query)
    while idx != -1:
        print(f"{p['source']} s.{p['page']} | ...{text[max(0, idx - 120):idx + 180]}...\n")
        idx = text.lower().find(query, idx + 1)