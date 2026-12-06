# İTÜ Yönetmelik Asistanı: Türkçe Soru-Cevap için RAG

[English](README.md) | **Türkçe**

[![CI](https://github.com/furkanefeoglu/itu-rag-asistan/actions/workflows/ci.yml/badge.svg)](https://github.com/furkanefeoglu/itu-rag-asistan/actions/workflows/ci.yml)
![Python 3.12](https://img.shields.io/badge/python-3.12-blue)
![Docker](https://img.shields.io/badge/docker-compose-2496ED)

İstanbul Teknik Üniversitesi lisans yönetmelikleri hakkındaki öğrenci sorularını Türkçe cevaplayan bir RAG (Retrieval-Augmented Generation) sistemi. Cevaptaki her bilgi kaynak sayfasıyla birlikte verilir. Bilgi belgelerde yoksa sistem tahmin yürütmek yerine bunu açıkça söyler.

Belge seti 10 resmi yönetmelikten (106 sayfa) oluşuyor. Test soruları öğrencilerin gerçekte yazdığı gibi: çoğu zaman Türkçe karakter kullanılmadan, kısaltmalarla ve birden fazla belgeye yayılan konularda.

Projenin odağı **ölçüm**. Her tasarım kararı sabit bir test setiyle değerlendirildi; final konfigürasyon, geliştirme boyunca hiç görülmemiş bir holdout setinde yalnızca bir kez ölçüldü.

## İçindekiler

- [Temel sonuçlar](#temel-sonuçlar)
- [Örnek](#örnek)
- [Mimari](#mimari)
- [Tasarım kararları](#tasarım-kararları)
- [Deneyler](#deneyler)
- [Değerlendirme metodolojisi](#değerlendirme-metodolojisi)
- [Hata analizi](#hata-analizi)
- [Sınırlamalar](#sınırlamalar)
- [Kurulum ve çalıştırma](#kurulum-ve-çalıştırma)
- [Proje yapısı](#proje-yapısı)
- [Gelecek çalışmalar](#gelecek-çalışmalar)

## Temel sonuçlar

| | Değer |
|---|---|
| **Cevap doğruluğu, holdout** (30 görülmemiş soru, tek ölçüm) | **%96.7** (29/30) |
| Cevap doğruluğu, dev seti (71 soru) | %95.8 |
| Sadakat: kaynaklarda açıkça yazan iddiaların oranı | %98.5 |
| Atıf isabeti | %99.0 |
| Arama hit@1 / MRR / nDCG@8 (holdout) | %96.0 / 0.980 / 0.961 |
| Gecikme, arama / üretim (ortalama, p95) | 177 / 409 ms · 4.9 / 10.0 sn |

Elle yazılmış ilk 41 soruda doğruluk, madde bazlı parçalama ve hibrit arama ile **%68.3**'ten (baseline) **%92.7**'ye çıktı:

![Her iyileştirme adımından sonra cevap doğruluğu](docs/accuracy_progression.png)

## Örnek

> **Soru:** *Final sinavina vefat nedeniyle giremeyen ogrenci ne zaman basvurur ve final mazeret sinavi ne zaman yapilir?*
>
> **Cevap:** Öğrencinin vefat belgesini sınav tarihinden itibaren en geç **5 iş günü** içinde ilgili Dekanlığa sunması gerekir [1][2]. Yarıyıl sonu mazeret sınavları, **yarıyıl sonu sınavlarını izleyen hafta** içinde [1] ve akademik takvimde belirtilen tarihlerde yapılır [4].
>
> *Getirilen kaynaklar: `lisans_yonetmeligi.pdf s.17`, `mazeret_esaslari.pdf s.3-4`, … (5 belgeden 8 parça), arama 95 ms, üretim 7.1 sn.*

Soru Türkçe karakter olmadan yazılmış (`sınavına` yerine `sinavina`) ve cevap iki ayrı yönetmeliği birleştiriyor.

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
        GEN -->|503 / 429| FB[Yedek model]
    end
    GEN --> API[FastAPI /ask]
    GEN --> UI[Streamlit demo]
```

| Aşama | Modül | Görevi |
|---|---|---|
| Ingestion | `ingest.py` | PyMuPDF ile sayfa metnini çıkarır, tarayıcı başlık ve altlıklarını temizler. `--images` ile büyük gömülü resimleri (tablo, formül) Gemini'nin görsel yeteneğiyle metne çevirir; sonuçlar içerik hash'iyle önbelleğe alınır. |
| Parçalama | `chunk.py` | Her yönetmelik maddesi bir parça olur ve başına `Belge - Madde N (Başlık)` eklenir. 2.500 karakteri aşan maddeler numaralı fıkra sınırlarından bölünür; bir fıkra asla ikiye ayrılmaz. Toplam 239 parça. |
| Doğrulama | `validate.py` | Belge başına madde sayısı, madde numarası atlamaları, satır kapsaması, çok kısa parçalar ve metne aktarılmamış resimleri raporlar. Uyarı varsa sıfırdan farklı çıkış kodu döner. |
| Arama | `retrieve.py` | Vektör arama (Qdrant'ta bge-m3) ve kendi yazdığım BM25 30'ar aday getirir; adaylar RRF (k = 60) ile birleştirilir. Opsiyonel cross-encoder reranker modu da var. |
| Üretim | `generate.py` | Yalnızca getirilen kaynaklardan, `[n]` atıflı cevap üretir. Çok parçalı soruda her parçayı cevaplar, eksik kalan kısmı belirtir. Kota hatalarında tekrar dener ya da yedek modele geçer. |
| Servis | `api.py` | `GET /health` ve `POST /ask`; cevap, sayfa aralıklarıyla kaynaklar, kullanılan model ve gecikmeyi döner. |

## Tasarım kararları

**Karakter sayısına göre değil, maddeye göre parçalama.** Yönetmelikler numaralı maddelerden oluşur. 1.500 karakterlik sabit parçalar koşulları ikiye bölüyor ve ilgisiz maddeleri aynı parçaya koyuyordu. Belge ve başlık bilgisi eklenmiş madde bazlı parçalar, tek başına doğruluğu %68.3'ten %85.4'e çıkardı.

**Türkçeye uyarlanmış BM25'i sıfırdan yazmak.** Öğrenciler sık sık Türkçe karakter kullanmadan yazıyor; Türkçe de eklemeli bir dil (*sınav*, *sınavı*, *sınavlarda*). Tokenizer Türkçe harfleri ASCII'ye indiriyor ve kelimeleri ilk 5 harfe kısaltıyor; bu, basit bir kök bulma yaklaşımı. BM25 tek başına hit@1'de vektör aramayı geçti (%77.1'e karşı %65.7); ikisinin birleşimi her ikisinden de iyi sonuç verdi.

**Reranker'ı ölçüp kullanmamak.** Cross-encoder (`bge-reranker-v2-m3`) hit@1'i %80.0'dan %88.3'e çıkardı ama CPU'da sorgu başına yaklaşık 19 saniye sürdü. Hibrit arama gereken sayfaların %97'sini zaten ilk 8'e getiriyor ve LLM bu 8 parçanın hepsini okuyor. Bu yüzden pencere içindeki daha iyi sıralama cevapları çok az değiştiriyor. GPU olan ortamlar için `SEARCH_MODE=rerank` seçeneği duruyor.

**Ingestion'ı ayrıca doğrulamak.** Doğrulama raporu, arama ayarlarıyla düzeltilmesi mümkün olmayan iki sessiz hatayı yakaladı:
- Madde kalıbına uymayan iki madde.
- Resim olarak saklanmış bir not tablosu.

İkisi de [Hata analizi](#hata-analizi) bölümünde anlatılıyor.

## Deneyler

Her değişiklik aynı sorular üzerinde önce ve sonra ölçüldü. Birinci aşamada elle yazılmış 41 soru kullanıldı:

| Deney | Değişiklik | hit@1 | MRR | Doğruluk | Çok kaynaklı |
|---|---|---|---|---|---|
| baseline | 1.500 karakterlik sabit parçalar, vektör arama, top-5 | %54.3 | 0.637 | %68.3 | 4/10 |
| article | Başlıklı, madde bazlı parçalar | %68.6 | 0.803 | %85.4 | 5/10 |
| article_v2_k8 | Fıkra sınırında bölme, top-8, çok parçalı soru prompt'u | %65.7 | 0.775 | %90.2 | 7/10 |
| **hybrid_k8** | **BM25 + vektör arama, RRF ile birleştirme** | **%80.0** | **0.881** | **%92.7** | 7/10 |

Yalnızca arama (41 soru, top-8):

| Arama yöntemi | hit@1 | MRR | Recall@8 |
|---|---|---|---|
| Vektör (bge-m3) | %65.7 | 0.775 | %94.0 |
| BM25 (Türkçe uyarlamalı) | %77.1 | 0.862 | %92.6 |
| **Hibrit (RRF)** | **%80.0** | **0.881** | **%96.2** |

İkinci aşamada set, dev/holdout ayrımıyla 101 soruya çıkarıldı (dev sonuçları, 71 soru):

| Deney | Değişiklik | Doğruluk |
|---|---|---|
| hybrid_k8 | Genişletilmiş dev seti, yeni hakem modeli | %93.0 |
| **v3** | Madde kalıbı düzeltmesi + resimdeki tabloların metne çevrilmesi | **%95.8** |

Reranker karşılaştırması (dev seti, yalnızca arama):

| Ayar | hit@1 | MRR | Arama süresi |
|---|---|---|---|
| **Hibrit (kullanılan)** | %80.0 | 0.871 | **81 ms** |
| + `bge-reranker-v2-m3` (20 aday, 512 token) | **%88.3** | **0.936** | 18.8 sn |
| + `bge-reranker-v2-m3` (10 aday, 256 token) | %76.7 | 0.857 | 4.5 sn |
| + `mMiniLM` reranker (118M) | %71.7 | 0.822 | 0.45 sn |

Her çalıştırma `eval/results/` altına tam konfigürasyonu (modeller, hakem, arama modu, parçalama, top-k) ve soru bazında sonuçları içeren bir JSON dosyası yazar. Bu README'deki her sayı bir dosyaya kadar izlenebilir.

## Değerlendirme metodolojisi

**Test seti** (`eval/questions.csv`, 101 soru)

| | Dev (71) | Holdout (30) |
|---|---|---|
| Doğrudan (tek kaynak) | 40 | 18 |
| Çok kaynaklı | 20 | 7 |
| Cevapsız (belgelerde yok) | 11 | 5 |

- **q001–q041** gerçekçi öğrenci diliyle elle yazıldı.
- **q042–q101** Gemini ile taslak olarak üretildi, ardından her beklenen cevap ve kaynak sayfa **belgelerle elle karşılaştırılarak doğrulandı** (`eval/check_questions.py` ve `eval/dogrulama_holdout.md`).
- Yeni soruların konuları, henüz hiçbir sorunun kapsamadığı maddeler arasından rastgele seçildi (`eval/suggest_articles.py`). Böylece set, sistemin zaten iyi bildiği konulara kaymadı.
- **Holdout seti geliştirme boyunca hiç çalıştırılmadı.** Final konfigürasyon belirlendikten sonra bir kez ölçüldü.

**Metrikler**

| Metrik | Tanım |
|---|---|
| hit@k, MRR, nDCG@k | Beklenen sayfa ilk k parçada var mı, varsa ne kadar üstte? Bir parça birden fazla sayfaya yayılabildiği için sayfa aralığıyla eşleştirilir. |
| Recall@k (kapsama) | Beklenen sayfaların ne kadarı getirildi? Çok kaynaklı sorularda hit@k başarıyı abarttığı için eklendi. |
| Doğruluk | LLM hakem: cevap, referans cevaptaki temel bilgileri (sayı, koşul, evet/hayır) içeriyor mu? |
| Sadakat | Ayrı bir hakem çağrısı cevabı iddialara ayırır ve her iddianın kaynaklarda açıkça yazıp yazmadığını kontrol eder. |
| Atıf isabeti | `[n]` ile gösterilen kaynak, ilgili iddiayı gerçekten destekliyor mu? |

**Hakemin güvenilirliği.** Cevaplar `gemini-3.8-flash` ile üretiliyor, hakem ise `gemini-3.7-flash`. Rastgele seçilen 20 hakem kararı elle incelendi (`eval/review_judge.py`); hakem 20 kararın 19'unda insanla aynı fikirdeydi (%95). Tek anlaşmazlıkta hakem insandan daha katı davrandı, yani raporlanan skorlar gevşek bir hakem yüzünden şişmiş değil.

## Hata analizi

**Hâlâ başarısız olan sorular** (dev setinde 3 soru, hepsi çok kaynaklı):

- **q031:** *Devamsızlık yüzünden finale giremeyen öğrenci VF mi alır, mazeret sınavına girebilir mi?* Gereken 4 sayfanın yalnızca 2'si getiriliyor. VF kısmı doğru cevaplanıyor, ama bağlamda açık bir hüküm olmadığı için model mazeret kısmını cevaplamıyor.
- **q032:** *ÇAP öğrencisi ikinci anadalda dereceye girebilir mi?* Bütün kaynaklar getiriliyor, ama cevap iki parçalı bir koşulun yarısını atlıyor (50 krediye kadar 8, üzeri için 10 yarıyıl).
- **q033:** *Yaz okulu dersleri azami süreye ve ortalamaya sayılır mı?* Cevabın ikinci yarısı, getirilmeyen başka bir yönetmelikte.

Üçü de birden fazla belgeden bilgi gerektiriyor. Doğal sonraki adım, her alt soru için ayrı arama yapan query decomposition.

**Doğru ama kaynağa sadık olmayan cevap.** q087'de model iki maddeyi birleştirip doğru bir çıkarım yaptı. Hakem cevabı doğru saydı; sadakat metriği ise bu iddianın hiçbir kaynakta açıkça yazmadığını yakaladı. Doğruluk ve sadakatin ayrı raporlanmasının sebebi bu.

**Test setindeki etiket hatası.** Holdout'taki tek başarısız soru (q071, *Ek sınav başvuru tarihleri nedir?*) sistemin değil, referans cevabın hatası. Referans cevap bilginin belgelerde olmadığını söylüyordu; sistem ise `ek_sinav_hakki.pdf`'teki 2022 tarihlerini %100 sadakatle doğru buldu. Skor **düzeltilmedi**; holdout sonucu gerçek bir tek ölçüm olarak kaldı.

**Doğrulamanın bulduğu ingestion hataları**

- `MADDE 28` ve `MADDE 6` alışılmış tire olmadan yazıldığı için madde kalıbına uymuyor ve sessizce önceki maddenin içine karışıyordu. Kalıp düzeltildi ve birim testiyle güvenceye alındı.
- T-skoru dönüşüm tablosu ve yatay geçiş puan formülleri resim olarak gömülüydü; metin çıkarımı bunları göremiyordu. Artık `ingest.py --images` ile metne çevriliyorlar. Transkripsiyonlar orijinal resimlerle hücre hücre karşılaştırıldı ve bu düzeltme q096'yı yanlıştan doğruya çevirdi.

## Sınırlamalar

- **Küçük test seti.** 101 soruluk ve tek kişi tarafından doğrulanmış bir set olduğu için sonuçlar birkaç puanlık belirsizlik taşıyor.
- **Tek model ailesi.** Cevap üreten model, hakem ve sentetik soruları yazan model aynı aileden (Gemini); bu ortak bir yanlılık riski oluşturuyor. Hakemin elle kontrolü (%95 uyum) bu riski azaltıyor ama ortadan kaldırmıyor.
- **Sabit kopya.** Belgeler üniversite sitesinden PDF olarak kaydedildi. Yönetmelik güncellenirse yeniden ingest gerekiyor.
- **Basit kök bulma.** 5 harflik önek çekimli halleri iyi grupluyor (`sınavı`, `sınavlarda` → `sinav`), ama zıt anlamlı kelimeleri de birleştirebiliyor (`başarılı` / `başarısız` → `basar`). Morfolojik analiz (ör. Zemberek) denenmedi.

## Kurulum ve çalıştırma

**Gereksinimler:** Python 3.12, [uv](https://docs.astral.sh/uv/), Docker ve bir [Gemini API anahtarı](https://aistudio.google.com/apikey).

Yönetmelik PDF'leri bu depoda paylaşılmıyor. [sis.itu.edu.tr/TR/mevzuat](https://www.sis.itu.edu.tr/TR/mevzuat/) sayfalarını PDF olarak `data/raw/` klasörüne, `src/itu_rag_asistan/chunk.py` içindeki `DOC_TITLES` listesindeki dosya adlarıyla kaydedin.

```bash
cp .env.example .env                                    # ardından GEMINI_API_KEY değerini girin
uv sync                                                 # bağımlılıkları kurar
docker compose up -d qdrant                             # vektör veritabanını başlatır

uv run python -m itu_rag_asistan.ingest --images        # PDF -> metin (+ resimdeki tablolar)
uv run python -m itu_rag_asistan.chunk --mode article   # madde bazlı parçalar
uv run python -m itu_rag_asistan.validate               # ingestion raporu
uv run python -m itu_rag_asistan.index                  # embedding ve Qdrant'a yükleme

docker compose up -d --build                            # API: http://localhost:8000/docs
uv run streamlit run app/streamlit_app.py               # demo arayüzü
```

API'ye soru sormak:

```bash
curl -X POST http://localhost:8000/ask \
  -H "Content-Type: application/json" \
  -d '{"question": "Staj kaç iş günü olmalı?"}'
```

Değerlendirme ve testler:

```bash
uv run python eval/run_eval.py --set dev --retrieval-only     # yalnızca arama metrikleri (LLM maliyeti yok)
uv run python eval/run_eval.py --set dev --faithfulness       # doğruluk + sadakat + atıf
uv run python eval/run_eval.py --set dev --search bm25        # vector | bm25 | hybrid | rerank
uv run python eval/review_judge.py eval/results/<dosya>.json --n 20   # hakemi elle kontrol
uv run pytest -v
```

## Proje yapısı

```
src/itu_rag_asistan/   ingestion, parçalama, doğrulama, arama, üretim, API
app/                   Streamlit demo
eval/                  test seti, değerlendirme, hakem kontrolü, doğrulama notları
eval/results/          yukarıdaki her deneyin JSON çıktısı
tests/                 birim testleri (parçalama, BM25/RRF, metrikler, doğrulama)
docs/                  grafikler
Dockerfile, docker-compose.yml, .github/workflows/ci.yml
```

## Gelecek çalışmalar

- Çok kaynaklı sorular için query decomposition (kalan hataların ortak sebebi).
- Aynı aile yanlılığını kontrol etmek için farklı bir model ailesinden hakem.
- BM25'te morfolojik analiz (Zemberek) ile önek tabanlı kök bulmanın karşılaştırılması.
- Reranker gecikmesinin GPU'da ölçülmesi.

---

**Furkan Efeoğlu**, İstanbul Teknik Üniversitesi. Yönetmelik belgeleri İstanbul Teknik Üniversitesi'ne aittir ve burada araştırma ve eğitim amacıyla kullanılmıştır.
