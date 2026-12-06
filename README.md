# ITU Regulations Assistant: Retrieval-Augmented QA for Turkish

**English** | [Türkçe](README.tr.md)

[![CI](https://github.com/furkanefeoglu/itu-rag-asistan/actions/workflows/ci.yml/badge.svg)](https://github.com/furkanefeoglu/itu-rag-asistan/actions/workflows/ci.yml)
![Python 3.12](https://img.shields.io/badge/python-3.12-blue)
![Docker](https://img.shields.io/badge/docker-compose-2496ED)

A retrieval-augmented generation (RAG) system that answers student questions about Istanbul Technical University's undergraduate regulations in Turkish. Every claim in an answer cites the source page. If the documents do not contain the answer, the system says so instead of guessing.

The corpus contains 10 official regulation documents (106 pages). Questions are written the way students actually type them: often without Turkish characters, with abbreviations, and spanning more than one document.

The project's focus is **measurement**. Every design decision was evaluated against a fixed test set, and the final configuration was scored exactly once on a held-out set it had never seen.

## Contents

- [Key results](#key-results)
- [Example](#example)
- [Architecture](#architecture)
- [Design decisions](#design-decisions)
- [Experiments](#experiments)
- [Evaluation methodology](#evaluation-methodology)
- [Error analysis](#error-analysis)
- [Limitations](#limitations)
- [Getting started](#getting-started)
- [Repository structure](#repository-structure)
- [Future work](#future-work)

## Key results

| | Value |
|---|---|
| **Answer accuracy, held-out set** (30 unseen questions, single run) | **96.7%** (29/30) |
| Answer accuracy, dev set (71 questions) | 95.8% |
| Faithfulness: claims explicitly supported by the cited sources | 98.5% |
| Citation precision | 99.0% |
| Retrieval hit@1 / MRR / nDCG@8 (held-out) | 96.0% / 0.980 / 0.961 |
| Latency, retrieval / generation (mean, p95) | 177 / 409 ms · 4.9 / 10.0 s |

On the original 41 hand-written questions, accuracy went from **68.3%** (baseline) to **92.7%** through article-aware chunking and hybrid retrieval:

![Answer accuracy after each improvement](docs/accuracy_progression_en.png)

## Example

> **Question:** *Final sinavina vefat nedeniyle giremeyen ogrenci ne zaman basvurur ve final mazeret sinavi ne zaman yapilir?*
> (A student missed the final exam because of a death in the family. When do they apply, and when is the make-up exam held?)
>
> **Answer (translated):** The student must submit the death certificate to the faculty within **5 working days** of the exam date [1][2]. Final make-up exams are held **in the week following the final exams** [1], on the dates set in the academic calendar [4].
>
> *Retrieved sources: `lisans_yonetmeligi.pdf p.17`, `mazeret_esaslari.pdf p.3-4`, … (8 chunks from 5 documents), retrieval 95 ms, generation 7.1 s.*

The question is written without Turkish characters (`sinavina` instead of `sınavına`), and the answer combines two different regulations.

## Architecture

```mermaid
flowchart LR
    subgraph Ingestion["Ingestion (offline)"]
        PDF[Regulation PDFs] --> ING[ingest.py<br/>text + tables in images]
        ING --> CH[chunk.py<br/>article / paragraph chunks]
        CH --> VAL[validate.py<br/>missing articles, coverage, images]
        CH --> IDX[index.py<br/>bge-m3 embeddings]
        IDX --> QD[(Qdrant)]
    end
    subgraph Query["Query"]
        Q[Question] --> VS[Vector search<br/>top 30]
        Q --> BM[BM25<br/>top 30]
        QD --> VS
        CH -.-> BM
        VS --> RRF[Reciprocal Rank Fusion<br/>top 8]
        BM --> RRF
        RRF --> GEN[Gemini<br/>grounded answer + citations]
        GEN -->|503 / 429| FB[Fallback model]
    end
    GEN --> API[FastAPI /ask]
    GEN --> UI[Streamlit demo]
```

| Stage | Module | Responsibility |
|---|---|---|
| Ingestion | `ingest.py` | Extracts page text with PyMuPDF and removes browser headers and footers. With `--images`, large embedded images (tables, formulas) are transcribed by a multimodal Gemini call and cached by content hash. |
| Chunking | `chunk.py` | One chunk per regulation article, prefixed with `Document - Article N (Title)`. Articles over 2,500 characters are split at numbered-paragraph boundaries, so a paragraph is never cut in half. 239 chunks in total. |
| Validation | `validate.py` | Reports article counts, gaps in article numbering, line coverage, very short chunks and untranscribed images per document. Exits non-zero on warnings. |
| Retrieval | `retrieve.py` | Dense search (bge-m3 in Qdrant) and a custom BM25 each return 30 candidates, fused with RRF (k = 60). An optional cross-encoder reranking mode is also available. |
| Generation | `generate.py` | Answers only from the retrieved sources, with `[n]` citations. It answers each part of a multi-part question, states which part is missing, and retries or switches to a fallback model on rate limits. |
| Serving | `api.py` | `GET /health` and `POST /ask`, which returns the answer, sources with page ranges, the model used and latency. |

## Design decisions

**Chunk by article, not by character count.** Regulations are organised into numbered articles (*Madde*). Fixed 1,500-character chunks split conditions across chunks and mixed unrelated articles together. Article-based chunks with a document and title header raised accuracy from 68.3% to 85.4% on their own.

**Write BM25 from scratch with Turkish normalisation.** Students often type without Turkish characters, and Turkish is agglutinative (*sınav*, *sınavı*, *sınavlarda*). The tokenizer folds Turkish letters to ASCII and truncates tokens to a 5-character prefix, a cheap stand-in for stemming. BM25 alone beat dense retrieval on hit@1 (77.1% vs 65.7%), and fusing the two was better than either.

**Measure the reranker, then leave it out.** A cross-encoder (`bge-reranker-v2-m3`) improved hit@1 from 80.0% to 88.3%, but cost about 19 seconds per query on CPU. Hybrid retrieval already places 97% of the required pages in the top 8, and the LLM reads all 8. Better ranking inside that window therefore changes answers very little. Reranking stays available as `SEARCH_MODE=rerank` for GPU deployments.

**Validate ingestion explicitly.** The validation report found two silent failures that no retrieval tuning could have fixed:
- Two articles that did not match the article pattern.
- A grading table stored as an image.

Both are described under [Error analysis](#error-analysis).

## Experiments

Each change was measured before and after on the same questions. Phase 1 used the 41 hand-written questions:

| Run | Change | hit@1 | MRR | Accuracy | Multi-source |
|---|---|---|---|---|---|
| baseline | Fixed 1,500-char chunks, dense retrieval, top-5 | 54.3% | 0.637 | 68.3% | 4/10 |
| article | Article-based chunks with headers | 68.6% | 0.803 | 85.4% | 5/10 |
| article_v2_k8 | Paragraph-boundary splits, top-8, multi-part prompt | 65.7% | 0.775 | 90.2% | 7/10 |
| **hybrid_k8** | **BM25 + dense retrieval, fused with RRF** | **80.0%** | **0.881** | **92.7%** | 7/10 |

Retrieval only (41 questions, top-8):

| Retriever | hit@1 | MRR | Recall@8 |
|---|---|---|---|
| Dense (bge-m3) | 65.7% | 0.775 | 94.0% |
| BM25 (Turkish-normalised) | 77.1% | 0.862 | 92.6% |
| **Hybrid (RRF)** | **80.0%** | **0.881** | **96.2%** |

In phase 2 the set grew to 101 questions with a dev/held-out split (dev results, 71 questions):

| Run | Change | Accuracy |
|---|---|---|
| hybrid_k8 | Larger dev set, new judge model | 93.0% |
| **v3** | Article pattern fix + image tables transcribed | **95.8%** |

Reranker trade-off (dev set, retrieval only):

| Configuration | hit@1 | MRR | Retrieval latency |
|---|---|---|---|
| **Hybrid (deployed)** | 80.0% | 0.871 | **81 ms** |
| + `bge-reranker-v2-m3` (20 candidates, 512 tokens) | **88.3%** | **0.936** | 18.8 s |
| + `bge-reranker-v2-m3` (10 candidates, 256 tokens) | 76.7% | 0.857 | 4.5 s |
| + `mMiniLM` reranker (118M) | 71.7% | 0.822 | 0.45 s |

Every run writes a JSON file to `eval/results/` with its full configuration (models, judge, retrieval mode, chunking, top-k) and per-question results, so any number in this README can be traced to a file.

## Evaluation methodology

**Test set** (`eval/questions.csv`, 101 questions)

| | Dev (71) | Held-out (30) |
|---|---|---|
| Direct (single source) | 40 | 18 |
| Multi-source | 20 | 7 |
| Unanswerable (not in the documents) | 11 | 5 |

- **q001–q041** were written by hand in realistic student language.
- **q042–q101** were drafted with Gemini and then **verified by hand against the source documents**, including every expected answer and source page (see `eval/check_questions.py` and `eval/dogrulama_holdout.md`).
- Topics for the new questions were sampled at random from articles that no existing question covered (`eval/suggest_articles.py`). This keeps the set from drifting towards topics the system already handled well.
- The **held-out set was never run during development**. It was evaluated once, after the final configuration was fixed.

**Metrics**

| Metric | Definition |
|---|---|
| hit@k, MRR, nDCG@k | Whether, and how high, the expected page appears among the top-k chunks. Matched on page ranges, because a chunk can span pages. |
| Recall@k (coverage) | Fraction of expected pages retrieved. Added because hit@k overstates success on multi-source questions. |
| Accuracy | LLM judge: does the answer contain the key facts of the reference answer (numbers, conditions, yes/no)? |
| Faithfulness | A separate judge call splits the answer into claims and checks whether each claim is explicitly stated in the sources. |
| Citation precision | Whether the source cited with `[n]` actually supports the claim. |

**Judge reliability.** Answers are generated with `gemini-3.8-flash` and judged by `gemini-3.7-flash`. Twenty randomly sampled verdicts were reviewed by hand (`eval/review_judge.py`), and the judge agreed with the human reviewer on 19 of 20 (95%). In the one disagreement the judge was stricter than the human, so the reported scores are not inflated by a lenient judge.

## Error analysis

**Remaining failures** (3 dev questions, all multi-source):

- **q031:** *Does a student barred from the final for absence receive VF, and can they take a make-up exam?* Only 2 of the 4 required pages are retrieved. The VF part is answered correctly, but the model declines the make-up part because no explicit rule is in context.
- **q032:** *Can a double-major student graduate with honours in the second major?* All sources are retrieved, but the answer omits half of a two-part condition (8 semesters up to 50 credits, 10 semesters above).
- **q033:** *Do summer-school courses count towards the maximum study period and the GPA?* The second half of the answer sits in a different regulation that is not retrieved.

All three need evidence from several documents. Query decomposition, which retrieves separately for each sub-question, is the natural next step.

**Correct but not faithful.** In q087 the model combined two articles into a correct inference. The judge accepted the answer, while the faithfulness metric flagged the claim as not stated explicitly in any source. This is why accuracy and faithfulness are reported separately.

**A labelling error in the test set.** The only held-out failure (q071, *When are the additional-exam application dates?*) is a mistake in the reference answer, not in the system. The reference said the information was not in the documents, but the system correctly found the 2022 dates in `ek_sinav_hakki.pdf`, with 100% faithfulness. The score was **not corrected**, so the held-out result stays a genuine single run.

**Ingestion bugs found by validation**

- `MADDE 28` and `MADDE 6` were written without the usual dash, so they did not match the article pattern and were silently merged into the previous article. The pattern was fixed and covered by a unit test.
- The T-score conversion table and the transfer-admission formulas were embedded as images, invisible to text extraction. They are now transcribed by `ingest.py --images`. The transcriptions were checked against the original images cell by cell, and the fix turned q096 from wrong to correct.

## Limitations

- **Small test set.** With 101 questions, verified by a single person, the results carry an uncertainty of a few percentage points.
- **One model family.** The generator, the judge and the synthetic question writer are all Gemini models, which risks shared bias. The manual judge review (95% agreement) reduces this risk but does not remove it.
- **Static snapshot.** The documents were saved from the university website as PDFs. Regulation updates require re-ingestion.
- **Crude stemming.** The 5-character prefix groups inflections well (`sınavı`, `sınavlarda` → `sinav`), but can also merge opposites (`başarılı` / `başarısız` → `basar`). Morphological analysis (e.g. Zemberek) was not evaluated.

## Getting started

**Prerequisites:** Python 3.12, [uv](https://docs.astral.sh/uv/), Docker, and a [Gemini API key](https://aistudio.google.com/apikey).

The regulation PDFs are not redistributed in this repository. Save the pages from [sis.itu.edu.tr/TR/mevzuat](https://www.sis.itu.edu.tr/TR/mevzuat/) as PDF into `data/raw/`, using the file names listed in `DOC_TITLES` in `src/itu_rag_asistan/chunk.py`.

```bash
cp .env.example .env                                    # then set GEMINI_API_KEY
uv sync                                                 # install dependencies
docker compose up -d qdrant                             # start the vector database

uv run python -m itu_rag_asistan.ingest --images        # PDF -> text (+ tables in images)
uv run python -m itu_rag_asistan.chunk --mode article   # article-based chunks
uv run python -m itu_rag_asistan.validate               # ingestion report
uv run python -m itu_rag_asistan.index                  # embed and index into Qdrant

docker compose up -d --build                            # API at http://localhost:8000/docs
uv run streamlit run app/streamlit_app.py               # demo UI
```

Query the API:

```bash
curl -X POST http://localhost:8000/ask \
  -H "Content-Type: application/json" \
  -d '{"question": "Staj kaç iş günü olmalı?"}'
```

Run the evaluation and tests:

```bash
uv run python eval/run_eval.py --set dev --retrieval-only     # retrieval metrics only (no LLM cost)
uv run python eval/run_eval.py --set dev --faithfulness       # accuracy + faithfulness + citations
uv run python eval/run_eval.py --set dev --search bm25        # vector | bm25 | hybrid | rerank
uv run python eval/review_judge.py eval/results/<file>.json --n 20   # manual judge review
uv run pytest -v
```

## Repository structure

```
src/itu_rag_asistan/   ingestion, chunking, validation, retrieval, generation, API
app/                   Streamlit demo
eval/                  test set, evaluation runner, judge review, verification sheets
eval/results/          JSON output of every experiment reported above
tests/                 unit tests (chunking, BM25/RRF, metrics, validation)
docs/                  figures
Dockerfile, docker-compose.yml, .github/workflows/ci.yml
```

## Future work

- Query decomposition for multi-source questions, the shared cause of the remaining failures.
- A judge from a different model family, to check for same-family bias.
- Morphological analysis (Zemberek) compared with prefix stemming in BM25.
- Reranker latency on GPU.

---

Built by **Furkan Efeoğlu**, Istanbul Technical University. The regulation documents belong to Istanbul Technical University and are used here for research and educational purposes.
