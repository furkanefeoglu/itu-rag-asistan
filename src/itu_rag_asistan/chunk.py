"""pages.jsonl'deki sayfaları parçalara böler ve chunks.jsonl'e yazar.

İki mod var:
  fixed   : her sayfayı ~1500 karakterlik, 200 örtüşmeli parçalara böler (baseline)
  article : her "MADDE N" ayrı parça olur; madde sayfa sınırını aşsa da bölünmez.
            Çok uzun maddeler fıkra ("(1)", "(2)") sınırlarından bölünür.
            Madde içermeyen belgeler fixed moduna düşer.

Kullanım:
  uv run python -m itu_rag_asistan.chunk --mode article
"""
import argparse
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PAGES_FILE = ROOT / "data" / "processed" / "pages.jsonl"
OUT_FILE = ROOT / "data" / "processed" / "chunks.jsonl"

CHUNK_SIZE = 1500    # karakter (fixed mod)
OVERLAP = 200        # karakter (fixed mod)
MAX_ARTICLE = 2500   # bundan uzun maddeler fıkra sınırlarından alt parçalara bölünür

# Her parçanın başına eklenecek okunabilir belge adları
DOC_TITLES = {
    "derece_esaslari.pdf": "Derece Belirleme Esasları",
    "ders_degerlendirme_esaslari.pdf": "Ders Değerlendirme Esasları",
    "ek_sinav_hakki.pdf": "Ek Sınav Hakkı Uygulama Esasları",
    "hazirlik_yonetmeligi.pdf": "İngilizce Hazırlık Yönetmeliği",
    "lisans_yonetmeligi.pdf": "Lisans Eğitim ve Öğretim Yönetmeliği",
    "mazeret_esaslari.pdf": "Mazeret Esasları",
    "muafiyet_intibak.pdf": "Muafiyet ve İntibak Yönergesi",
    "staj_genel_esaslari.pdf": "Staj Genel Esasları",
    "yatay_gecis_cap_yandal.pdf": "Yatay Geçiş, Çift Anadal ve Yandal Yönergesi",
    "yaz_ogretimi_yonetmeligi.pdf": "Yaz Öğretimi Yönetmeliği",
}

# Satır başında madde başlangıçları: "MADDE 12 –", "Madde 3-", "MADDE 28 (Değişik...)", "MADDE 6 a)"
# Numaradan sonra tire, parantez ya da "a)" gelmeli; böylece "Madde 12'de belirtilen..." gibi atıflar yakalanmaz.
ARTICLE_RE = re.compile(r"^\s*(?:MADDE|Madde)\s*(\d+)\s*(?=[-–(]|[a-zçğışöü]\))", re.MULTILINE)
# Madde içindeki "(1)", "(2)" fıkra başlangıçları (satır başında)
PARAGRAPH_RE = re.compile(r"\n(?=\(\d+\))")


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


def split_article(body: str, max_size: int = MAX_ARTICLE) -> list[str]:
    """Uzun bir maddeyi fıkra sınırlarından ("(1)", "(2)"...) böler, fıkraları bölmeden paketler.
    Tek başına çok uzun olan fıkra satır bazlı bölünür."""
    if len(body) <= max_size:
        return [body]
    parts, current = [], ""
    for para in PARAGRAPH_RE.split(body):
        if len(para) > max_size:
            if current:
                parts.append(current)
                current = ""
            parts += split_text(para)
            continue
        if current and len(current) + len(para) + 1 > max_size:
            parts.append(current)
            current = para
        else:
            current = f"{current}\n{para}" if current else para
    if current:
        parts.append(current)
    return parts


def fixed_chunks(doc_pages: list[dict]) -> list[dict]:
    chunks = []
    for p in doc_pages:
        for i, text in enumerate(split_text(p["text"])):
            chunks.append({
                "id": f"{p['source']}-p{p['page']}-c{i}",
                "source": p["source"],
                "page": p["page"],
                "page_end": p["page"],
                "text": text,
            })
    return chunks


def article_chunks(doc_pages: list[dict]) -> list[dict]:
    source = doc_pages[0]["source"]

    # Belgenin tüm sayfalarını tek metne birleştir, her sayfanın başladığı yeri not et
    full, page_starts = "", []
    for p in doc_pages:
        page_starts.append((len(full), p["page"]))
        full += p["text"] + "\n"

    def page_at(offset: int) -> int:
        page = page_starts[0][1]
        for start, num in page_starts:
            if start <= offset:
                page = num
        return page

    # Madde başlangıçlarını bul. Bir önceki satır kısa bir başlıksa ("Amaç", "Staj süresi")
    # onu da maddeye dahil et.
    starts = []
    for m in ARTICLE_RE.finditer(full):
        start = m.start()
        prev_end = full.rfind("\n", 0, start)
        prev_start = full.rfind("\n", 0, prev_end) + 1
        prev_line = full[prev_start:prev_end].strip()
        is_title = (
            prev_end > 0
            and 0 < len(prev_line) <= 60
            and not prev_line.endswith((".", ":", ";"))
            and not ARTICLE_RE.match(prev_line)  # önceki satır başka bir madde değilse
        )
        if is_title:
            title, start = prev_line, prev_start
        else:
            title = ""
        starts.append((start, m.group(1), title))

    if not starts:
        return fixed_chunks(doc_pages)

    doc_title = DOC_TITLES.get(source, source)
    chunks = []

    # İlk maddeden önceki kısım (belge başlığı, giriş)
    preamble = full[: starts[0][0]].strip()
    if preamble:
        chunks.append({
            "id": f"{source}-giris",
            "source": source,
            "page": page_at(0),
            "page_end": page_at(starts[0][0]),
            "text": f"{doc_title} - Giriş\n{preamble}",
        })

    for i, (start, num, title) in enumerate(starts):
        end = starts[i + 1][0] if i + 1 < len(starts) else len(full)
        body = full[start:end].strip()
        header = f"{doc_title} - Madde {num}" + (f" ({title})" if title else "")
        parts = split_article(body)
        cursor = start
        for j, part in enumerate(parts):
            # Alt parçanın belgedeki gerçek yerini bul ki sayfa aralığı doğru olsun
            part_start = full.find(part[:80], cursor)
            part_start = part_start if part_start >= 0 else cursor
            part_end = part_start + len(part)
            cursor = part_start + 1
            chunks.append({
                "id": f"{source}-m{num}-{j}",
                "source": source,
                "page": page_at(part_start),
                "page_end": page_at(part_end - 1),
                "article": int(num),
                "text": f"{header}\n{part}",
            })
    return chunks


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["fixed", "article"], default="article")
    args = parser.parse_args()

    pages = [json.loads(line) for line in PAGES_FILE.open(encoding="utf-8")]
    by_doc: dict[str, list[dict]] = {}
    for p in pages:
        by_doc.setdefault(p["source"], []).append(p)

    chunks = []
    for doc_pages in by_doc.values():
        doc_pages.sort(key=lambda p: p["page"])
        chunks += fixed_chunks(doc_pages) if args.mode == "fixed" else article_chunks(doc_pages)
    for c in chunks:
        c["chunking"] = args.mode  # değerlendirme sonuçlarına hangi modun indekslendiği yazılsın

    with OUT_FILE.open("w", encoding="utf-8") as f:
        for c in chunks:
            f.write(json.dumps(c, ensure_ascii=False) + "\n")

    lengths = [len(c["text"]) for c in chunks]
    print(f"Mod: {args.mode} | {len(pages)} sayfa -> {len(chunks)} parça")
    print(f"Uzunluk: ort {sum(lengths) // len(lengths)}, min {min(lengths)}, maks {max(lengths)}")


if __name__ == "__main__":
    main()
