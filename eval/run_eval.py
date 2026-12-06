"""Test setini çalıştırır: arama (hit@k, MRR) ve cevap doğruluğunu (LLM hakem) ölçer."""
import argparse
import csv
import json
import math
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path

from google.genai import errors, types

from itu_rag_asistan import config
from itu_rag_asistan.generate import answer, format_context, get_client
from itu_rag_asistan.retrieve import search

ROOT = Path(__file__).resolve().parents[1]
QUESTIONS_FILE = ROOT / "eval" / "questions.csv"
RESULTS_DIR = ROOT / "eval" / "results"

JUDGE_PROMPT = """Bir soru-cevap sisteminin cevabını değerlendiriyorsun.

SORU: {question}
BEKLENEN CEVAP: {expected}
SİSTEMİN CEVABI: {actual}

Kurallar:
- Sistemin cevabı beklenen cevaptaki temel bilgileri (sayılar, koşullar, evet/hayır) doğru içeriyorsa "dogru": true.
- Fazladan doğru detay vermek sorun değil. Beklenenle çelişen ya da eksik temel bilgi varsa false.
- Beklenen cevap "Belgelerde bu bilgi yok" ise: sistem bulamadığını söylediyse true, bir cevap uydurduysa false.

Sadece şu JSON'u döndür: {{"dogru": true veya false, "gerekce": "tek cümle"}}"""


FAITHFULNESS_PROMPT = """Bir soru-cevap sisteminin cevabının KAYNAKLARA SADAKATİNİ değerlendiriyorsun.
Doğru cevabın ne olduğuyla ilgilenmiyorsun; sadece cevaptaki her iddianın verilen kaynaklarda yazıp yazmadığına bakıyorsun.

KAYNAKLAR:
{context}

CEVAP:
{answer}

Görev:
1. Cevabı tek tek doğrulanabilir iddialara ayır (sayı, koşul, süre, kural içeren her cümle bir iddia).
2. Her iddia için: hangi kaynak numaralarına atıf yapılmış ([1], [2]...)?
3. "destekleniyor": iddia, kaynakların HERHANGİ birinde açıkça yazıyor mu?
4. "atif_destekliyor": atıf yapılan kaynak(lar) bu iddiayı gerçekten içeriyor mu? Atıf yoksa false.
"Bulamadım" gibi ifadeler iddia sayılmaz.

Sadece şu JSON'u döndür:
{{"iddialar": [{{"iddia": "kısa özet", "atif": [1], "destekleniyor": true, "atif_destekliyor": true}}]}}"""


def faithfulness(answer_text: str, sources: list[dict], model: str) -> dict:
    """Cevaptaki iddiaların kaynaklarda geçip geçmediğini ve atıfların doğruluğunu ölçer."""
    response = get_client().models.generate_content(
        model=model,
        contents=FAITHFULNESS_PROMPT.format(context=format_context(sources), answer=answer_text),
        config=types.GenerateContentConfig(temperature=0, response_mime_type="application/json"),
    )
    claims = json.loads(response.text).get("iddialar", [])
    cited = [c for c in claims if c.get("atif")]
    return {
        "iddia_sayisi": len(claims),
        "sadakat": sum(bool(c.get("destekleniyor")) for c in claims) / len(claims) if claims else None,
        "atif_isabeti": sum(bool(c.get("atif_destekliyor")) for c in cited) / len(cited) if cited else None,
        "desteklenmeyen": [c.get("iddia", "") for c in claims if not c.get("destekleniyor")],
    }


def with_retry(fn, *args, tries=5, **kwargs):
    """Gemini meşgulken (429/503) bekleyip tekrar dener."""
    for attempt in range(tries):
        try:
            return fn(*args, **kwargs)
        except errors.APIError as e:
            if "per day" in str(e):
                raise  # günlük kota bitti, beklemenin anlamı yok
            if e.code not in (429, 503) or attempt == tries - 1:
                raise
            wait = 10 * (attempt + 1)
            print(f"   API meşgul ({e.code}), {wait} sn bekleniyor...")
            time.sleep(wait)


def judge(question: str, expected: str, actual: str, model: str) -> dict:
    """Cevabı beklenen cevapla karşılaştırır. Hakem, cevabı üreten modelden farklı olmalı
    (aynı model kendi cevabına karşı daha hoşgörülü olabilir)."""
    response = get_client().models.generate_content(
        model=model,
        contents=JUDGE_PROMPT.format(question=question, expected=expected, actual=actual),
        config=types.GenerateContentConfig(temperature=0, response_mime_type="application/json"),
    )
    return json.loads(response.text)


def expected_locations(row: dict) -> set[tuple[str, int]]:
    if row["tur"] == "cevapsiz":
        return set()
    docs = row["kaynak_belge"].split(";")
    pages = [int(p) for p in row["sayfa"].split(";")]
    return {(d, p) for d in docs for p in pages}


def covers(chunk: dict, doc: str, page: int) -> bool:
    """Parça bu belgenin bu sayfasını içeriyor mu? (madde parçaları birden fazla sayfaya yayılabilir)"""
    return chunk["source"] == doc and chunk["page"] <= page <= chunk.get("page_end", chunk["page"])


def first_hit_rank(sources: list[dict], expected: set) -> int | None:
    for rank, s in enumerate(sources, start=1):
        if any(covers(s, d, p) for d, p in expected):
            return rank
    return None


def coverage(sources: list[dict], row: dict) -> float | None:
    """Beklenen sayfaların ne kadarı getirildi? Çok kaynaklı sorularda hit@k'dan daha anlamlı."""
    if row["tur"] == "cevapsiz":
        return None
    docs = row["kaynak_belge"].split(";")
    pages = [int(p) for p in row["sayfa"].split(";")]
    found = sum(any(covers(s, d, p) for s in sources for d in docs) for p in pages)
    return found / len(pages)


def ndcg(sources: list[dict], row: dict) -> float | None:
    """nDCG@k: doğru sayfalar listenin ne kadar üstünde? Her beklenen sayfa bir kez puan alır."""
    if row["tur"] == "cevapsiz":
        return None
    docs = row["kaynak_belge"].split(";")
    remaining = {int(p) for p in row["sayfa"].split(";")}
    n_gold = len(remaining)
    dcg = 0.0
    for rank, s in enumerate(sources, start=1):
        found = {p for p in remaining if any(covers(s, d, p) for d in docs)}
        if found:
            dcg += 1 / math.log2(rank + 1)
            remaining -= found
    ideal = sum(1 / math.log2(r + 1) for r in range(1, min(n_gold, len(sources)) + 1))
    return dcg / ideal if ideal else 0.0


def label(chunk: dict) -> str:
    end = chunk.get("page_end", chunk["page"])
    pages = f"s.{chunk['page']}" if end == chunk["page"] else f"s.{chunk['page']}-{end}"
    return f"{chunk['source']} {pages}"


def summarize(results: list[dict], top_k: int) -> dict:
    answerable = [r for r in results if r["tur"] != "cevapsiz"]
    multi = [r for r in answerable if r["tur"] == "cok_kaynakli"]
    n = len(answerable)
    summary = {
        "hit@1": sum(r["hit_rank"] == 1 for r in answerable) / n,
        f"hit@{top_k}": sum(r["hit_rank"] is not None for r in answerable) / n,
        "mrr": sum(1 / r["hit_rank"] for r in answerable if r["hit_rank"]) / n,
        "kapsama": sum(r["kapsama"] for r in answerable) / n,  # = recall@k (beklenen sayfa bazında)
        f"ndcg@{top_k}": sum(r["ndcg"] for r in answerable) / n,
    }
    if multi:
        summary["tam_kapsama_cok_kaynakli"] = sum(r["kapsama"] == 1 for r in multi) / len(multi)
    for key in ("sadakat", "atif_isabeti"):
        values = [r[key] for r in results if r.get(key) is not None]
        if values:
            summary[key] = sum(values) / len(values)
    for key in ("retrieval_ms", "generation_ms"):
        values = sorted(r[key] for r in results if key in r)
        if values:
            summary[f"{key}_ort"] = sum(values) / len(values)
            summary[f"{key}_p95"] = values[int(0.95 * (len(values) - 1))]
    if "dogru" in results[0]:
        summary["dogruluk"] = sum(r["dogru"] for r in results) / len(results)
        for tur in ("dogrudan", "cok_kaynakli", "cevapsiz"):
            group = [r for r in results if r["tur"] == tur]
            if group:
                summary[f"dogruluk_{tur}"] = sum(r["dogru"] for r in group) / len(group)
    return summary


def evaluate(row: dict, args) -> tuple[dict, list[dict]]:
    """Tek bir soruyu çalıştırır: arama (+ cevap ve hakem). Paralel iş parçacıklarında çağrılır."""
    if args.retrieval_only:
        t0 = time.perf_counter()
        sources, generated = search(row["soru"], top_k=args.top_k, mode=args.search), None
        timing = {"retrieval_ms": int((time.perf_counter() - t0) * 1000)}
    else:
        result = with_retry(answer, row["soru"], top_k=args.top_k, mode=args.search)
        sources, generated = result["sources"], result["answer"]
        timing = {"retrieval_ms": result["retrieval_ms"], "generation_ms": result["generation_ms"]}

    expected = expected_locations(row)
    record = {
        "id": row["id"], "tur": row["tur"], "zorluk": row["zorluk"], "soru": row["soru"],
        "hit_rank": first_hit_rank(sources, expected) if expected else None,
        "kapsama": coverage(sources, row),
        "ndcg": ndcg(sources, row),
        "retrieved": [label(s) for s in sources],
        "answer": generated,
        **timing,
    }
    if not args.retrieval_only:
        verdict = with_retry(judge, row["soru"], row["beklenen_cevap"], generated, args.judge_model)
        record["dogru"] = bool(verdict.get("dogru"))
        record["gerekce"] = verdict.get("gerekce", "")
        if args.faithfulness:
            record.update(with_retry(faithfulness, generated, sources, args.judge_model))
    return record, sources


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--retrieval-only", action="store_true", help="LLM çağırmadan sadece aramayı ölç")
    parser.add_argument("--top-k", type=int, default=8)
    parser.add_argument("--search", choices=["vector", "bm25", "hybrid", "rerank"], default=config.SEARCH_MODE,
                        help="Arama modu (varsayılan: config.SEARCH_MODE)")
    parser.add_argument("--tag", default="baseline", help="Sonuç dosyasının adına eklenecek etiket")
    parser.add_argument("--workers", type=int, default=8, help="Aynı anda kaç soru işlensin (1 = sırayla)")
    parser.add_argument("--set", choices=["dev", "holdout", "all"], default="dev",
                        help="dev: geliştirmede kullanılan sorular, holdout: sadece final ölçüm için")
    parser.add_argument("--faithfulness", action="store_true",
                        help="Cevaptaki iddiaların kaynaklarda geçip geçmediğini de ölç (soru başına +1 LLM çağrısı)")
    parser.add_argument("--judge-model", default=config.JUDGE_MODEL, help="Hakem model (cevap modelinden farklı olmalı)")
    args = parser.parse_args()

    with QUESTIONS_FILE.open(encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    if args.set != "all":
        rows = [r for r in rows if r.get("set", "dev") == args.set]
    if args.set == "holdout":
        print("UYARI: holdout seti sadece final ölçüm içindir. Sonuca bakıp ayar yapma!")
    print(f"{len(rows)} soru ({args.set})")

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    partial = RESULTS_DIR / f"partial_{args.tag}_{args.set}{'_ret' if args.retrieval_only else ''}.jsonl"
    done = {}
    if partial.exists():
        done = {r["id"]: r for r in map(json.loads, partial.open(encoding="utf-8"))}
        print(f"{len(done)} soru önceki çalıştırmadan alındı.")
    todo = [row for row in rows if row["id"] not in done]

    # Modeli, BM25 indeksini ve Qdrant bağlantısını bir kez yükle; yoksa her iş parçacığı ayrı yüklemeye çalışır
    last_sources = search("ısınma", top_k=1, mode=args.search)

    start = time.time()
    new_records = {}
    lock = threading.Lock()  # partial dosyasına aynı anda iki iş parçacığı yazmasın
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(evaluate, row, args): row for row in todo}
        for n, future in enumerate(as_completed(futures), start=1):
            row = futures[future]
            record, sources = future.result()
            last_sources = sources or last_sources
            new_records[row["id"]] = record
            status = "" if args.retrieval_only else (" DOGRU" if record["dogru"] else " YANLIS")
            print(f"[{n}/{len(todo)}] {row['id']}{status}: {row['soru'][:60]}")
            with lock, partial.open("a", encoding="utf-8") as f:
                f.write(json.dumps(record, ensure_ascii=False) + "\n")
    print(f"Süre: {time.time() - start:.0f} sn")

    # Sonuçları test setindeki sırayla birleştir (paralelde bitiş sırası karışık olur)
    results = [done.get(row["id"]) or new_records[row["id"]] for row in rows]

    summary = summarize(results, args.top_k)
    chunking = last_sources[0].get("chunking", "fixed") if last_sources else "?"
    out = RESULTS_DIR / f"{datetime.now():%Y%m%d_%H%M}_{args.tag}_{args.set}.json"
    out.write_text(json.dumps({
        "tag": args.tag,
        "config": {
            "set": args.set,
            "n": len(rows),
            "llm": None if args.retrieval_only else config.LLM_MODEL,
            "judge": None if args.retrieval_only else args.judge_model,
            "faithfulness": args.faithfulness,
            "embed": config.EMBED_MODEL,
            "top_k": args.top_k,
            "search": args.search,
            "rerank": {"model": config.RERANK_MODEL, "candidates": config.RERANK_CANDIDATES,
                       "max_len": config.RERANK_MAX_LEN} if args.search == "rerank" else None,
            "chunking": chunking,
        },
        "summary": summary,
        "results": results,
    }, ensure_ascii=False, indent=2), encoding="utf-8")

    print("\n=== ÖZET ===")
    for k, v in summary.items():
        if k.endswith(("_ort", "_p95")):
            print(f"{k:26} {v:.0f} ms")
        elif k == "mrr" or k.startswith("ndcg"):
            print(f"{k:26} {v:.3f}")
        else:
            print(f"{k:26} {v:.1%}")
    print(f"\nDetaylar: {out}")
    partial.unlink()


if __name__ == "__main__":
    main()