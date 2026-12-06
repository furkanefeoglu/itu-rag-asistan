"""chunk.py: madde bazlı parçalama testleri."""
from itu_rag_asistan.chunk import article_chunks, split_article, split_text


def make_pages(*texts, source="lisans_yonetmeligi.pdf"):
    return [{"source": source, "page": i, "text": t} for i, t in enumerate(texts, start=1)]


def test_split_text_respects_size_and_overlap():
    text = "\n".join(f"satır {i} " + "x" * 50 for i in range(100))
    parts = split_text(text, size=500, overlap=100)
    assert len(parts) > 1
    assert all(len(p) <= 500 + 100 for p in parts)
    assert parts[0][-100:] in parts[1]  # örtüşme bir sonraki parçaya taşınmalı


def test_each_article_becomes_one_chunk_with_header():
    pages = make_pages(
        "YÖNETMELİK\nAmaç\nMADDE 1 – (1) Amaç metni.\nKapsam\nMADDE 2 – (1) Kapsam metni.",
    )
    chunks = article_chunks(pages)
    articles = [c for c in chunks if "article" in c]
    assert [c["article"] for c in articles] == [1, 2]
    assert articles[0]["text"].startswith("Lisans Eğitim ve Öğretim Yönetmeliği - Madde 1 (Amaç)")
    assert "Kapsam metni" not in articles[0]["text"]


def test_article_spanning_two_pages_gets_page_range():
    pages = make_pages(
        "Staj süresi\nMADDE 5 – (1) İlk sayfadaki kısım",
        "ikinci sayfadaki devamı.\nYürürlük\nMADDE 6 – (1) Yürürlük.",
    )
    madde5 = next(c for c in article_chunks(pages) if c.get("article") == 5)
    assert (madde5["page"], madde5["page_end"]) == (1, 2)
    assert "ikinci sayfadaki devamı" in madde5["text"]


def test_consecutive_repealed_articles_are_not_titles():
    pages = make_pages(
        "Madde 20- (Mülga: Senato)\nMadde 21- (Mülga: Senato)\nMadde 22- Öğrenciler staj yapar.",
        source="staj_genel_esaslari.pdf",
    )
    chunks = {c["article"]: c for c in article_chunks(pages) if "article" in c}
    assert set(chunks) == {20, 21, 22}
    assert "Madde 21-" not in chunks[22]["text"].split("\n", 1)[0]  # başlık satırı önceki madde olmamalı


def test_long_article_is_split_on_paragraph_boundaries():
    paragraphs = [f"({i}) " + "kelime " * 80 for i in range(1, 8)]
    body = "MADDE 9 – " + "\n".join(paragraphs)
    parts = split_article(body, max_size=1200)
    assert len(parts) > 1
    for part in parts:
        for p in paragraphs:
            # bir fıkra ya tamamen bu parçadadır ya da hiç yoktur, ikiye bölünmez
            assert p.strip() in part or p[:20] not in part


def test_document_without_articles_falls_back_to_fixed():
    pages = make_pages("Sadece düz metin.\nMadde yok.", source="derece_esaslari.pdf")
    chunks = article_chunks(pages)
    assert len(chunks) == 1
    assert "article" not in chunks[0]


def test_article_regex_handles_format_variants():
    from itu_rag_asistan.chunk import ARTICLE_RE

    assert ARTICLE_RE.match("MADDE 28\xa0(Değişik Cümle:RG-26/01/2020)")  # tire yok, parantez var
    assert ARTICLE_RE.match("MADDE 6 a) Bir dersin ...")                 # tire yok, bent var
    assert ARTICLE_RE.match("Madde 7- Öğrencinin ...")
    assert not ARTICLE_RE.match("Madde 12'de belirtilen koşullar")         # atıf, madde başlangıcı değil
