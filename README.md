# İTÜ RAG Asistanı

İTÜ lisans yönetmelikleri (10 belge, 106 sayfa) üzerinde Türkçe soru cevaplayan, cevabını kaynak göstererek veren bir RAG (Retrieval-Augmented Generation) sistemi.

**Stack:** BAAI/bge-m3 embedding · Qdrant (Docker) · Gemini (cevap üretimi) · Streamlit arayüzü · uv

## Nasıl çalışır?

1. `ingest.py` PDF'lerden metni çıkarır, sayfa başlık/altlıklarını temizler (`pages.jsonl`)
2. `chunk.py` metni 1500 karakterlik, 200 karakter örtüşmeli parçalara böler (`chunks.jsonl`, 180 parça)
3. `index.py` parçaları bge-m3 ile vektöre çevirip Qdrant'a yükler
4. `retrieve.py` soruya en yakın 5 parçayı getirir
5. `generate.py` Gemini'ye sadece bu kaynaklardan, `[n]` atıflı cevap verdirir; bilgi yoksa "bulamadım" der

## Kurulum

```powershell
uv sync
docker compose up -d                      # Qdrant
# .env içine GEMINI_API_KEY=... ekle
uv run python -m itu_rag_asistan.ingest
uv run python -m itu_rag_asistan.chunk
uv run python -m itu_rag_asistan.index
uv run streamlit run app/streamlit_app.py
```

## Değerlendirme

Elle hazırlanmış 41 soruluk test seti (`eval/questions.csv`):

| Tür | Adet | Açıklama |
|---|---|---|
| Doğrudan | 25 | Cevabı tek bir maddede olan sorular |
| Çok kaynaklı | 10 | Birden fazla madde/belgeyi birleştirmeyi gerektiren sorular |
| Cevapsız | 6 | Belgelerde olmayan bilgi (sistem "bulamadım" demeli) |

Sorular gerçek öğrenci diliyle yazıldı (Türkçe karakter yok, kısaltma ve yazım hatası var).

**Metrikler**
- **hit@k:** Doğru kaynak sayfa ilk k sonuç içinde mi? (35 cevaplanabilir soru)
- **MRR:** Doğru sayfanın sırasının tersinin ortalaması
- **Doğruluk:** Cevap beklenen cevapla uyumlu mu? (LLM-as-judge, Gemini)

```powershell
uv run python eval/run_eval.py --tag baseline            # tam değerlendirme
uv run python eval/run_eval.py --retrieval-only --tag x  # sadece arama, LLM maliyeti yok
```

### Sonuçlar

**Tam değerlendirme (arama + cevap)**

| Deney | Chunking | Arama | hit@1 | hit@5 | MRR | Doğruluk | Doğrudan | Çok kaynaklı | Cevapsız |
|---|---|---|---|---|---|---|---|---|---|
| baseline | sabit 1500 / 200 | vektör (bge-m3), top-5 | 54.3% | 77.1% | 0.637 | 68.3% (28/41) | 72% (18/25) | 40% (4/10) | 100% (6/6) |
| article | madde bazlı + başlık | vektör (bge-m3), top-5 | 68.6% | 100% | 0.803 | 85.4% (35/41) | 96% (24/25) | 50% (5/10) | 100% (6/6) |
| article_k8_prompt2 | madde bazlı + başlık | vektör, top-8, yeni prompt | 68.6% | 100% | 0.803 | 85.4% (35/41) | 96% (24/25) | 50% (5/10) | 100% (6/6) |
| article_v2_k8 | madde + fıkra sınırında bölme | vektör, top-8, yeni prompt | 65.7% | 100% | 0.775 | 90.2% (37/41) | 96% (24/25) | 70% (7/10) | 100% (6/6) |
| **hybrid_k8** | madde + fıkra sınırında bölme | **hibrit (BM25 + vektör, RRF)**, top-8 | **80.0%** | 100% | **0.881** | **92.7% (38/41)** | **100% (25/25)** | 70% (7/10) | 100% (6/6) |

**Sadece arama (`--retrieval-only`)**

*Kapsama:* beklenen sayfaların ne kadarı ilk 5'te geldi. *Tam kapsama:* çok kaynaklı sorularda gereken sayfaların hepsi geldi mi?

| Deney | Chunking | Arama | hit@1 | hit@5 | MRR | Kapsama | Tam kapsama (çok kaynaklı) |
|---|---|---|---|---|---|---|---|
| fixed_v2 | sabit 1500 / 200 | vektör, top-5 | 54.3% | 80.0% | 0.642 | 66.9% | 30% |
| article | madde bazlı + başlık | vektör, top-5 | 68.6% | 100% | 0.803 | 91.7% | 60% |
| vector_k8 | madde + fıkra | vektör, top-8 | 65.7% | 100% | 0.775 | 94.0% | 70% |
| bm25_k8 | madde + fıkra | BM25, top-8 | 77.1% | 97.1% | 0.862 | 92.6% | 70% |
| **hybrid_k8** | madde + fıkra | **BM25 + vektör (RRF)**, top-8 | **80.0%** | **100%** | **0.881** | **96.2%** | 70% |

Not: article_v2_k8 öncesinde q029'un beklenen cevabı düzeltildi (soru öğrencinin sıralamasını vermediği için kesin "Hayır" yanlıştı).

`fixed_v2`, baseline'ın düzeltilmiş test seti (q022 sayfa bilgisi) ve yeni metriklerle tekrarıdır.

### Hata analizi (baseline)

- **Darboğaz retrieval.** Yanlış cevaplanan 7 doğrudan sorunun 7'sinde de doğru sayfa ilk 5'te yok (q006, q009, q011, q012, q015, q019, q041). Model bu durumda uydurmak yerine "bulamadım" diyor, yani generation tarafı güvenilir.
- **Çok kaynaklı sorularda eksik kapsama.** Yanlış 6 sorunun hepsinde gerekli sayfalardan en az biri gelmiyor. hit@k burada yanıltıcı: tek bir doğru sayfa yetiyor, ama cevap için hepsi lazım.
- **Kısmi bilgide fazla temkinli.** q025 ve q031'de ilgili kaynak gelmesine rağmen model hiç cevap vermedi; kısmi cevap + "şu kısmı bulamadım" daha faydalı olurdu.
- **Halüsinasyon yok.** 6 cevapsız sorunun 6'sında sistem doğru şekilde "bulamadım" dedi.

### Sonraki adımlar

- ~~Madde bazlı chunking~~ (yapıldı: hit@5 %80 → %100)
- ~~Hibrit arama: BM25 + vektör, RRF ile birleştirme~~ (yapıldı: hit@1 %65.7 → %80, doğruluk %92.7). BM25 harici paket olmadan yazıldı; Türkçe için ASCII'ye indirme + 5 harflik kök kullanılıyor.
- Reranker (bge-reranker-v2-m3)
- ~~Çok kaynaklı sorular için kapsama metriği~~ (yapıldı)
- Çok kaynaklı sorular için soru ayrıştırma (query decomposition)
