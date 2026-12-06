"""Ingestion ve chunking çıktısını kontrol eder; sessizce kaybolan içeriği yakalamak için.

Kontroller:
  - Belge başına sayfa, karakter, madde ve parça sayısı
  - Madde numaralarında atlama veya tekrar (ör. 12'den 14'e geçilmiş)
  - Çok kısa parçalar
  - Sayfa metninin parçalara ne kadar aktarıldığı (kapsama)
  - PDF'te büyük resim olup metne aktarılmamış sayfalar (resim olarak duran tablolar)

Kullanım:
  uv run python -m itu_rag_asistan.validate
Uyarı varsa çıkış kodu 1 olur (CI'da kullanılabilir).
"""
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PAGES_FILE = ROOT / "data" / "processed" / "pages.jsonl"
CHUNKS_FILE = ROOT / "data" / "processed" / "chunks.jsonl"
RAW_DIR = ROOT / "data" / "raw"

MIN_CHUNK_BODY = 80      # başlık hariç bundan kısa parça şüpheli
MIN_LINE_COVERAGE = 0.98  # sayfa satırlarının en az bu kadarı bir parçada geçmeli
IMAGE_MARKER = "[Görselden aktarılan içerik]"
MIN_IMAGE_AREA = 40_000

# Elle kontrol edilmiş, kaynağın kendisinden gelen numara atlamaları (ör. yönetmelikte 16'dan sonra 27 geliyor)
KNOWN_GAPS = {
    "hazirlik_yonetmeligi.pdf": set(range(17, 27)),
}


def article_issues(numbers: list[int], known_gaps: set[int] = frozenset()) -> list[str]:
    issues = []
    counts = Counter(numbers)
    dups = sorted(n for n, c in counts.items() if c > 1)
    if dups:
        issues.append(f"tekrar eden madde no: {dups}")
    if numbers:
        missing = sorted(set(range(1, max(numbers) + 1)) - set(numbers) - known_gaps)
        if missing:
            issues.append(f"eksik madde no: {missing}")
    return issues


def images_without_text(pages: dict) -> list[tuple[str, int]]:
    """PDF'te büyük resmi olan ama metninde görsel içeriği bulunmayan sayfalar."""
    try:
        import pymupdf
    except ImportError:
        return []
    result = []
    for pdf_path in sorted(RAW_DIR.glob("*.pdf")):
        with pymupdf.open(pdf_path) as doc:
            for page_no, page in enumerate(doc, start=1):
                big = [
                    img for img in page.get_images(full=True)
                    if (lambda pix: pix.width * pix.height)(pymupdf.Pixmap(doc, img[0])) >= MIN_IMAGE_AREA
                ]
                if big and IMAGE_MARKER not in pages.get((pdf_path.name, page_no), ""):
                    result.append((pdf_path.name, page_no))
    return result


def main() -> int:
    pages = {}
    for line in PAGES_FILE.open(encoding="utf-8"):
        p = json.loads(line)
        pages[(p["source"], p["page"])] = p["text"]
    chunks = [json.loads(line) for line in CHUNKS_FILE.open(encoding="utf-8")]

    by_doc = defaultdict(list)
    for c in chunks:
        by_doc[c["source"]].append(c)
    docs = sorted({src for src, _ in pages})

    warnings, notes = [], []  # uyarı = düzeltilmeli, not = bilgi amaçlı (ör. kısa "Yürürlük" maddeleri)
    print(f"{'Belge':34} {'sayfa':>5} {'karakter':>8} {'madde':>5} {'parça':>5} {'kapsama':>8}")
    for doc in docs:
        doc_pages = {n: t for (s, n), t in pages.items() if s == doc}
        doc_chunks = by_doc[doc]
        chunk_text = "\n".join(c["text"] for c in doc_chunks)

        # Kapsama: sayfadaki her satır en az bir parçada geçiyor mu?
        lines = [ln.strip() for t in doc_pages.values() for ln in t.split("\n") if ln.strip()]
        covered = sum(ln in chunk_text for ln in lines) / len(lines) if lines else 1.0

        numbers = [c["article"] for c in doc_chunks if "article" in c and c["id"].endswith("-0")]
        print(f"{doc:34} {len(doc_pages):5} {sum(map(len, doc_pages.values())):8} "
              f"{len(numbers):5} {len(doc_chunks):5} {covered:8.1%}")

        for issue in article_issues(numbers, KNOWN_GAPS.get(doc, set())):
            warnings.append(f"{doc}: {issue}")
        if covered < MIN_LINE_COVERAGE:
            warnings.append(f"{doc}: sayfa satırlarının sadece %{covered * 100:.1f}'i parçalarda var")
        for c in doc_chunks:
            body = c["text"].split("\n", 1)[1] if "article" in c and "\n" in c["text"] else c["text"]
            if len(body.strip()) < MIN_CHUNK_BODY and "Mülga" not in body:
                notes.append(f"{doc}: kısa parça {c['id']} ({len(body.strip())} karakter): {body.strip()[:60]!r}")

    for doc, page in images_without_text(pages):
        warnings.append(f"{doc} s.{page}: büyük resim var ama metne aktarılmamış (tablo olabilir, --images ile ingest et)")

    print(f"\n{len(notes)} not (bilgi amaçlı)")
    for n in notes:
        print(f"  - {n}")
    print(f"\n{len(warnings)} uyarı")
    for w in warnings:
        print(f"  ! {w}")
    return 1 if warnings else 0


if __name__ == "__main__":
    sys.exit(main())
