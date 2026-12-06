# İTÜ Yönetmelik Asistanı: Türkçe RAG

[![CI](https://github.com/furkanefeoglu/itu-rag-asistan/actions/workflows/ci.yml/badge.svg)](https://github.com/furkanefeoglu/itu-rag-asistan/actions/workflows/ci.yml)

İTÜ lisans yönetmelikleri (10 belge, 106 sayfa) üzerinde Türkçe soru cevaplayan ve her bilgiye kaynak gösteren bir RAG (Retrieval-Augmented Generation) sistemi. Öğrencinin "ÇAP başvurusu için GNO kaç olmalı?" gibi sorularını yönetmelik maddelerinden cevaplar; belgede olmayan bilgiyi uydurmak yerine "bulamadım" der.

**Öne çıkanlar**

- Cevap doğruluğu baseline'da **%68.3** iken her adımı ölçerek **%96.7**'ye çıktı (sistemin hiç görmediği 30 soruluk holdout seti).
- Kaynağa sadakat **%98.5**, atıf isabeti **%99**: cevaptaki iddialar gösterilen kaynakta gerçekten yazıyor.
- **Hibrit arama:** bge-m3 vektör araması + harici paketsiz yazılmış, Türkçe'ye uyarlanmış **BM25**, Reciprocal Rank Fusion ile birleştiriliyor.
- **Madde bazlı chunking:** yönetmelik yapısına göre parçalama ve ingestion doğrulama raporu. Bu rapor, sessizce kaybolan maddeleri ve PDF'te **resim olarak duran tabloları** yakaladı.
- **Üretim tarafı:** FastAPI, Docker Compose, Gemini meşgulken yedek modele geçiş, gecikme ölçümü, GitHub Actions'ta birim testleri.

**Stack:** Python · BAAI/bge-m3 · Qdrant · Gemini · FastAPI · Docker Compose · Streamlit · pytest · uv

![Cevap doğruluğu gelişimi](docs/accuracy_progression.png)

## Mimari

```mermaid
flowchart LR
    subgraph Ingestion["Ingestion (bir kez)"]
        PDF[PDF yönetmelikler] --> ING[ingest.py<br/>metin + resimdeki tablolar]
        ING --> CH[chunk.py<br/>madde / fıkra bazlı parçalar]
        CH --> VAL[validate.py<br/>eksik madde, kapsama, resim kontrolü]
        CH --> IDX[index.py<br/>bge-m3 embedding]
        IDX --> QD[(Qdrant)]
    end
    subgraph Query["Sorgu"]
        Q[Soru] --> VS[Vektör arama<br/>ilk 30]
        Q --> BM[BM25<br/>ilk 30]
        QD --> VS
        CH -.-> BM
        VS --> RRF[RRF birleştirme<br/>ilk 8]
        BM --> RRF
        RRF --> GEN[Gemini<br/>kaynaklı cevap + atıflar]
        GEN -->|503/429| FB[Yedek model]
    end
    GEN --> API[FastAPI /ask]
    GEN --> UI[Streamlit]
```

| Adım | Dosya | Ne yapar |
|---|---|---|
| Ingestion | `ingest.py` | PDF'ten sayfa metnini çıkarır, tarayıcı başlık/altlıklarını temizler. `--images` ile büyük resimleri (tablolar, formüller) Gemini'nin görsel yeteneğiyle metne çevirir; sonuç önbelleğe alınır. |
| Chunking | `chunk.py` | Her yönetmelik maddesi ayrı parça; başına `Belge - Madde N (Başlık)` eklenir. 2500 karakteri aşan maddeler fıkra (`(1)`, `(2)`) sınırlarından bölünür; bir fıkra asla ikiye ayrılmaz. 239 parça. |
| Doğrulama | `validate.py` | Belge başına madde sayısı, numara atlamaları, satır kapsaması, kısa parçalar ve metne aktarılmamış resimleri raporlar. |
| Arama | `retrieve.py` | Vektör (bge-m3/Qdrant) ve BM25'ten 30'ar aday alır, RRF ile birleştirir. BM25, Türkçe harfleri ASCII'ye indirir (`başvuru` = `basvuru`) ve 5 harflik kök kullanır. Opsiyonel cross-encoder reranker. |
| Üretim | `generate.py` | Sadece verilen kaynaklardan, `[n]` atıflı cevap. Çok parçalı soruda her parçayı ayrı cevaplar; kısmi bilgi varsa eksik kısmı belirtir. 503/429'da yedek modele geçer. |
| Servis | `api.py` | `GET /health`, `POST /ask` (cevap, kaynaklar, kullanılan model, gecikme). |

## Sonuçlar

### Final (holdout: 30 görülmemiş soru, tek ölçüm)

| Metrik | Değer |
|---|---|
| **Cevap doğruluğu** | **%96.7** (29/30) |
| Doğrudan / Çok kaynaklı / Cevapsız | 18/18 · 7/7 · 4/5 |
| Kaynağa sadakat | %98.5 |
| Atıf isabeti | %99.0 |
| hit@1 / MRR / nDCG@8 | %96.0 / 0.980 / 0.961 |
| Arama süresi (ort / p95) | 177 ms / 409 ms |
| Cevap üretim süresi (ort / p95) | 4.9 sn / 10.0 sn |

Dev setinde (71 soru, final ayar) doğruluk **%95.8**, sadakat **%99.6**.

### Deney günlüğü

Her değişiklik aynı test setiyle önce/sonra ölçüldü. İlk aşama, elle yazılmış 41 soruyla yapıldı:

| Deney | Değişiklik | hit@1 | MRR | Doğruluk | Çok kaynaklı |
|---|---|---|---|---|---|
| baseline | 1500 karakterlik sabit parçalar, vektör, top-5 | %54.3 | 0.637 | %68.3 | 4/10 |
| article | Madde bazlı parçalar + başlık | %68.6 | 0.803 | %85.4 | 5/10 |
| article_v2_k8 | Fıkra sınırında bölme, top-8, çok parçalı soru prompt'u | %65.7 | 0.775 | %90.2 | 7/10 |
| **hybrid_k8** | **BM25 + vektör, RRF** | **%80.0** | **0.881** | **%92.7** | 7/10 |

Arama yöntemlerinin karşılaştırması (sadece arama, 41 soru, top-8):

| Arama | hit@1 | MRR | Kapsama (recall) |
|---|---|---|---|
| Vektör (bge-m3) | %65.7 | 0.775 | %94.0 |
| BM25 (Türkçe uyarlamalı) | %77.1 | 0.862 | %92.6 |
| **Hibrit (RRF)** | **%80.0** | **0.881** | **%96.2** |

İkinci aşamada set 101 soruya çıkarıldı ve ingestion hataları düzeltildi (71 dev sorusu):

| Deney | Değişiklik | Doğruluk |
|---|---|---|
| hybrid_k8 | 71 soruluk dev seti, yeni hakem | %93.0 |
| **v3** | Madde regex düzeltmesi + resimdeki tablolar metne çevrildi | **%95.8** |

### Reranker: ölçüldü, kullanılmadı

`bge-reranker-v2-m3` cross-encoder sıralamayı belirgin iyileştirdi ama CPU'da sorgu başına 19 saniye sürdü. Hızlandırma denemeleri kaliteyi hibritin altına düşürdü (71 dev sorusu, sadece arama):

| Ayar | hit@1 | MRR | Arama süresi |
|---|---|---|---|
| **Hibrit (kullanılan)** | %80.0 | 0.871 | **81 ms** |
| + reranker (20 aday, 512 token) | **%88.3** | **0.936** | 18.8 sn |
| + reranker (10 aday, 256 token) | %76.7 | 0.857 | 4.5 sn |
| + küçük reranker (mMiniLM, 118M) | %71.7 | 0.822 | 0.45 sn |

Ayrıca hibrit arama gereken sayfaların %97'sini zaten ilk 8'e getiriyor ve LLM bu 8 parçanın hepsini görüyor. Bu yüzden sıralamadaki iyileşme cevaba az yansır. GPU olan ortamda `SEARCH_MODE=rerank` ile açılabilir.

## Değerlendirme metodolojisi

**Test seti** (`eval/questions.csv`): 101 soru.

| | Dev (71) | Holdout (30) |
|---|---|---|
| Doğrudan | 40 | 18 |
| Çok kaynaklı | 20 | 7 |
| Cevapsız (belgede yok) | 11 | 5 |

- **q001-q041** elle yazıldı. Gerçek öğrenci diliyle: Türkçe karakter yok, kısaltmalar ve yazım hataları var.
- **q042-q101** Gemini ile taslak olarak üretildi ve **beklenen cevapların her biri belgeden elle doğrulandı**. Kaynak sayfa kontrolü için `eval/check_questions.py` ve `eval/dogrulama_holdout.md` kullanıldı.
- Yeni soruların konuları `eval/suggest_articles.py` ile **henüz soru sorulmamış maddelerden rastgele** seçildi; böylece set, sistemin iyi bildiği konulara kaymadı.
- **Holdout seti** geliştirme boyunca hiç çalıştırılmadı. Final ayar belirlendikten sonra **bir kez** ölçüldü.

**Metrikler**

| Metrik | Tanım |
|---|---|
| hit@k, MRR, nDCG@k | Beklenen sayfa(lar) ilk k parçada mı, ne kadar üstte? Bir parça birden fazla sayfaya yayılabildiği için sayfa aralığıyla kontrol edilir. |
| Kapsama (recall@k) | Beklenen sayfaların ne kadarı getirildi? Çok kaynaklı sorularda hit@k yanıltıcı olduğu için eklendi. |
| Doğruluk | LLM hakem: cevap, beklenen cevaptaki temel bilgileri (sayı, koşul, evet/hayır) içeriyor mu? |
| Sadakat | Ayrı bir hakem çağrısı cevabı iddialara ayırır: her iddia kaynaklarda açıkça yazıyor mu? |
| Atıf isabeti | `[n]` ile gösterilen kaynak, o iddiayı gerçekten içeriyor mu? |

**Hakemin güvenilirliği:** Cevaplar `gemini-3.8-flash` ile üretiliyor, hakem `gemini-3.7-flash`. Hakemin 20 rastgele kararı elle kontrol edildi (`eval/review_judge.py`): **%95 uyum** (19/20). Tek anlaşmazlıkta hakem insandan daha katı davrandı, yani skorlar şişirilmiyor.

## Hata analizi

**Hâlâ başarısız olan sorular** (dev setinde 3 soru, hepsi çok kaynaklı):

- **q031** *"Devamsızlıktan finale giremeyen öğrenci VF mi alır, mazeret sınavına girebilir mi?"* Gerekli 4 sayfanın sadece 2'si geliyor. Model "VF alır" kısmını doğru cevaplıyor ama mazeret kısmında kaynakta açık hüküm göremeyince "bulamadım" diyor.
- **q032** *"ÇAP öğrencisi ikinci anadalda dereceye girebilir mi?"* Kaynakların hepsi geliyor, ama model "50 krediye kadar 8, üstü için 10 yarıyıl" koşulunun yarısını atlıyor.
- **q033** *"Yaz okulu dersleri azami süreye sayılır mı, ortalamaya katılır mı?"* İkinci kısmın cevabı başka bir yönetmelikte; o sayfa getirilmiyor.

Ortak sorun: cevabı birden fazla belgeye dağılmış sorular. Bir sonraki adım, soruyu alt sorulara ayırıp (query decomposition) her birini ayrı aramak.

**Doğru ama kaynağa tam sadık olmayan cevap:** q087'de model iki maddeden doğru bir **çıkarım** yaptı ("tekrarda yeni dönemin yarıyıl içi notları geçerli olur"). Hakem cevabı doğru saydı, ama sadakat metriği bu iddianın kaynakta açıkça yazmadığını yakaladı. Doğruluk ve sadakatin ayrı ölçülmesinin sebebi bu.

**Test setindeki hata:** Holdout'taki tek başarısız soru (q071, "ek sınav başvuru tarihleri nedir?") aslında bir **etiket hatası**. Beklenen cevap "belgelerde yok" diyordu, ama sistem `ek_sinav_hakki.pdf`'teki 2022 tarihlerini doğru buldu (sadakat %100). Sonucu değiştirmedim; holdout skoru olduğu gibi raporlandı.

**Ingestion doğrulamasının bulduğu hatalar:**

- `MADDE 28` (sınav sonuçlarına itiraz) ve `MADDE 6` tiresiz yazıldığı için madde kalıbına uymuyor ve önceki maddenin içine gömülüyordu. Kalıp düzeltildi ve test eklendi.
- T-skoru dönüşüm tablosu ve yatay geçiş puan formülleri PDF'te **resim** olarak duruyordu, metin çıkarımı bunları hiç görmüyordu. `ingest.py --images` ile metne çevrildi; T-skoru tablosu orijinaliyle hücre hücre karşılaştırıldı. Bu düzeltme q096'yı yanlıştan doğruya çevirdi.

## Bilinen sınırlamalar

- Test seti küçük (101 soru) ve tek bir kişi tarafından doğrulandı. Sonuçlar ±birkaç puanlık belirsizlik taşır.
- Cevap modeli, hakem ve sentetik soruların üreticisi aynı model ailesinden (Gemini). Bu ortak bir yanlılık riski taşır; insan kontrolü (%95 uyum) bu riski azaltır ama ortadan kaldırmaz.
- Belgeler tarayıcıdan "PDF olarak kaydet" ile alındı; yönetmelik güncellenirse yeniden ingest gerekir.
- BM25'in 5 harflik kökü basit bir yaklaşım: `sınavı`/`sınavlarda` → `sinav` gibi ekleri iyi topluyor, ama zıt anlamlı kelimeleri de birleştirebiliyor (`başarılı`/`başarısız` → `basar`). Morfolojik analiz (Zemberek) denenmedi.

## Çalıştırma

```powershell
# .env: GEMINI_API_KEY=...
uv sync
docker compose up -d qdrant                               # Qdrant
uv run python -m itu_rag_asistan.ingest --images          # PDF -> metin (+ resimdeki tablolar)
uv run python -m itu_rag_asistan.chunk --mode article     # madde bazlı parçalar
uv run python -m itu_rag_asistan.validate                 # ingestion kontrol raporu
uv run python -m itu_rag_asistan.index                    # embedding -> Qdrant
docker compose up -d --build                              # API: http://localhost:8000/docs
uv run streamlit run app/streamlit_app.py                 # demo arayüzü
```

API örneği:

```powershell
Invoke-RestMethod -Method Post -Uri http://localhost:8000/ask -ContentType "application/json" -Body '{"question": "Staj kaç iş günü olmalı?"}'
```

Değerlendirme:

```powershell
uv run python eval/run_eval.py --set dev --retrieval-only               # sadece arama (ücretsiz)
uv run python eval/run_eval.py --set dev --faithfulness                 # doğruluk + sadakat + atıf
uv run python eval/run_eval.py --set dev --search vector|bm25|hybrid|rerank
uv run python eval/review_judge.py eval/results/<dosya>.json --n 20     # hakemi elle kontrol
uv run pytest -v                                                        # birim testleri
```

Her çalıştırma `eval/results/` altına konfigürasyonu (model, hakem, arama modu, chunking, top-k) ve soru bazında sonuçları içeren bir JSON yazar.

## Sonraki adımlar

- Çok kaynaklı sorular için **query decomposition** (kalan 3 hatanın ortak sebebi).
- Farklı bir model ailesinden hakem (ör. Claude veya açık kaynak bir model) ile yanlılık kontrolü.
- BM25 için morfolojik analiz (Zemberek) ile 5 harflik kökün karşılaştırması.
- Reranker'ın GPU'da ölçülmesi.
