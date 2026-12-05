"""PDF'lerden sayfa sayfa metin çıkarır ve data/processed/pages.jsonl'e yazar."""
import json
import re
from pathlib import Path

import pymupdf

ROOT = Path(__file__).resolve().parents[2]  # proje kök klasörü
RAW_DIR = ROOT / "data" / "raw"
OUT_FILE = ROOT / "data" / "processed" / "pages.jsonl"

TURKISH_CHARS = set("şğıöüçŞĞİÖÜÇ")
BROKEN_CHARS = set("�ÝÞÐýþð")  # kodlama bozulunca ş/ğ/ı yerine çıkan karakterler


def clean_text(text: str) -> str:
    lines = []
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        # Tarayıcının eklediği URL ve "1/5" gibi sayfa numarası satırlarını at
        if line.startswith("http") or re.fullmatch(r"\d+\s*/\s*\d+", line):
            continue
                # Tarayıcının eklediği yazdırma tarihi (ör. "5.12.2026 08:54")
        if re.fullmatch(r"\d{1,2}\.\d{1,2}\.\d{4}\s+\d{1,2}:\d{2}", line):
            continue
        # Tarayıcının eklediği sayfa başlığı (belge adını zaten "source" alanında tutuyoruz)
        if line.startswith("İTÜ ÖİDB |"):
            continue
        lines.append(line)
    return "\n".join(lines)


def extract_pages(pdf_path: Path) -> list[dict]:
    pages = []
    with pymupdf.open(pdf_path) as doc:
        for page_no, page in enumerate(doc, start=1):
            text = clean_text(page.get_text())
            if text:
                pages.append({"source": pdf_path.name, "page": page_no, "text": text})
    return pages


def main() -> None:
    OUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    all_pages = []
    for pdf_path in sorted(RAW_DIR.glob("*.pdf")):
        pages = extract_pages(pdf_path)
        full_text = "".join(p["text"] for p in pages)
        n_turkish = sum(ch in TURKISH_CHARS for ch in full_text)
        n_broken = sum(ch in BROKEN_CHARS for ch in full_text)
        print(f"{pdf_path.name:35} {len(pages):3} sayfa  {len(full_text):7} karakter  "
              f"Türkçe harf: {n_turkish:5}  bozuk: {n_broken}")
        all_pages.extend(pages)

    with OUT_FILE.open("w", encoding="utf-8") as f:
        for p in all_pages:
            f.write(json.dumps(p, ensure_ascii=False) + "\n")
    print(f"\nToplam {len(all_pages)} sayfa -> {OUT_FILE}")


if __name__ == "__main__":
    main()