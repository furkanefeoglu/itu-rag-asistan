"""PDF'lerden sayfa sayfa metin çıkarır ve data/processed/pages.jsonl'e yazar.

Bazı tablolar PDF'te resim olarak duruyor (ör. Ders Değerlendirme Esasları, Tablo 1) ve
get_text() bunları göremiyor. --images ile bu resimler Gemini'ye (çok modlu) gönderilip
metne çevrilir ve sayfa metninin sonuna eklenir. Sonuçlar image_text.json'da önbelleğe
alındığı için her resim sadece bir kez gönderilir.

Kullanım:
  uv run python -m itu_rag_asistan.ingest            # sadece metin
  uv run python -m itu_rag_asistan.ingest --images   # metin + resimdeki tablolar
"""
import argparse
import hashlib
import json
import re
from pathlib import Path

import pymupdf

ROOT = Path(__file__).resolve().parents[2]  # proje kök klasörü
RAW_DIR = ROOT / "data" / "raw"
OUT_FILE = ROOT / "data" / "processed" / "pages.jsonl"
IMAGE_CACHE = ROOT / "data" / "processed" / "image_text.json"

MIN_IMAGE_AREA = 40_000  # px²; küçük resimler (logo, tek satırlık formül) atlanır
IMAGE_MARKER = "[Görselden aktarılan içerik]"
IMAGE_PROMPT = """Bu görsel bir üniversite yönetmeliği PDF'inden alındı.
- İçinde tablo varsa, tabloyu Markdown tablo olarak BİREBİR aktar (başlıklar, tüm satır ve sütunlar).
- Formül varsa düz metin olarak yaz.
- Logo, imza veya süs ise sadece ATLA yaz.
Yorum veya açıklama ekleme."""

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


def describe_image(png: bytes) -> str:
    """Resmi Gemini'ye gönderip içindeki tabloyu/metni yazıya çevirir."""
    from google.genai import types

    from itu_rag_asistan import config
    from itu_rag_asistan.generate import get_client

    response = get_client().models.generate_content(
        model=config.LLM_MODEL,
        contents=[types.Part.from_bytes(data=png, mime_type="image/png"), IMAGE_PROMPT],
        config=types.GenerateContentConfig(temperature=0),
    )
    return response.text.strip()


def page_images(doc: pymupdf.Document, page: pymupdf.Page) -> list[bytes]:
    """Sayfadaki yeterince büyük resimleri PNG olarak döndürür."""
    images = []
    for img in page.get_images(full=True):
        pix = pymupdf.Pixmap(doc, img[0])
        if pix.width * pix.height < MIN_IMAGE_AREA:
            continue
        if pix.n - pix.alpha > 3:  # CMYK vb. ise RGB'ye çevir
            pix = pymupdf.Pixmap(pymupdf.csRGB, pix)
        images.append(pix.tobytes("png"))
    return images


def extract_pages(pdf_path: Path, with_images: bool = False, cache: dict | None = None) -> list[dict]:
    pages = []
    with pymupdf.open(pdf_path) as doc:
        for page_no, page in enumerate(doc, start=1):
            text = clean_text(page.get_text())
            if with_images:
                for png in page_images(doc, page):
                    key = hashlib.sha256(png).hexdigest()[:16]
                    if key not in cache:
                        print(f"   {pdf_path.name} s.{page_no}: resim metne çevriliyor...")
                        cache[key] = describe_image(png)
                    if cache[key] != "ATLA":
                        text += f"\n{IMAGE_MARKER}\n{cache[key]}"
            if text:
                pages.append({"source": pdf_path.name, "page": page_no, "text": text})
    return pages


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--images", action="store_true", help="Resimlerdeki tabloları Gemini ile metne çevir")
    args = parser.parse_args()

    OUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    cache = json.loads(IMAGE_CACHE.read_text(encoding="utf-8")) if IMAGE_CACHE.exists() else {}
    all_pages = []
    for pdf_path in sorted(RAW_DIR.glob("*.pdf")):
        pages = extract_pages(pdf_path, with_images=args.images, cache=cache)
        full_text = "".join(p["text"] for p in pages)
        n_turkish = sum(ch in TURKISH_CHARS for ch in full_text)
        n_broken = sum(ch in BROKEN_CHARS for ch in full_text)
        print(f"{pdf_path.name:35} {len(pages):3} sayfa  {len(full_text):7} karakter  "
              f"Türkçe harf: {n_turkish:5}  bozuk: {n_broken}")
        all_pages.extend(pages)

    if args.images:
        IMAGE_CACHE.write_text(json.dumps(cache, ensure_ascii=False, indent=2), encoding="utf-8")
    with OUT_FILE.open("w", encoding="utf-8") as f:
        for p in all_pages:
            f.write(json.dumps(p, ensure_ascii=False) + "\n")
    print(f"\nToplam {len(all_pages)} sayfa -> {OUT_FILE}")


if __name__ == "__main__":
    main()