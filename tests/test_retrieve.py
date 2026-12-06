"""retrieve.py: Türkçe tokenizer, BM25 ve RRF testleri (Qdrant ve model gerekmez)."""
from itu_rag_asistan.retrieve import BM25, rrf, tokenize


def test_tokenize_folds_turkish_characters_and_stems():
    assert tokenize("Başvurusu") == tokenize("basvurusu") == ["basvu"]
    assert tokenize("İTÜ ŞARTI") == ["itu", "sarti"]


def test_tokenize_drops_stopwords():
    assert tokenize("staj için kaç gün ve nedir") == ["staj", "gun"]


def test_bm25_ranks_matching_document_first():
    docs = [tokenize(t) for t in [
        "Yaz öğretimi yönetmeliği ders alma",
        "Program 2 (P2) düzeyi öğrencileri yeterlik sınavına girer",
        "Staj süresi en az 30 iş günüdür",
    ]]
    scores = BM25(docs).scores(tokenize("P2 kuru yeterlik sinavi"))
    assert max(range(3), key=lambda i: scores[i]) == 1
    assert scores[0] == 0


def test_rrf_rewards_chunks_found_by_both_methods():
    vector = [{"id": "a"}, {"id": "b"}, {"id": "c"}]
    bm25 = [{"id": "c"}, {"id": "d"}]
    fused = rrf([vector, bm25], top_k=4)
    ids = [c["id"] for c in fused]
    assert ids[0] == "c"            # iki listede de var -> en üstte
    assert set(ids) == {"a", "b", "c", "d"}
    assert fused[0]["score"] > fused[1]["score"]
