# Hybrid Search Engine — BM25 + Dense Vectors + Cross-Encoder Reranking

A two-stage hybrid search engine: sparse (BM25) and dense (vector)
retrieval run in parallel, combined with Reciprocal Rank Fusion, and
re-ranked by a cross-encoder for precision. Built incrementally, step by
step, with real tests at each stage — see "How this was built" below.

## Architecture

```
query
  │
  ├─────────────► BM25Retriever ──────┐
  │                (sparse, exact       │
  │                 keyword match)       ├──► Reciprocal Rank Fusion ──► top-50 ──► CrossEncoderReranker ──► top-k results
  │                                      │        (RRF)
  └─────────────► VectorRetriever ────┘
                   (dense, semantic
                    similarity)
```

- **BM25** (`retrieval/bm25_retriever.py`): exact term matching, fast, no training needed.
- **Vector retrieval** (`retrieval/vector_retriever.py`): embedding-based semantic similarity via an ANN-backed vector store.
- **RRF fusion** (`retrieval/fusion.py`): combines both rankings by rank position, not raw score — sidesteps the fact that BM25 scores and cosine similarities live on incompatible scales.
- **Cross-encoder rerank** (`rerank/cross_encoder.py`): expensive, precise joint (query, passage) scoring, applied only to the top-50 fused candidates — never the whole corpus.
- **API** (`api/main.py`, `api/search_service.py`): FastAPI wrapper around a framework-independent search function.
- **Evaluation** (`eval/evaluate.py`): NDCG@10 + P50/P95 latency across BM25-only / dense-only / fused / fused+reranked.

## Quick start

### Option A — Docker (recommended, self-contained)
```bash
docker compose up --build
curl "http://localhost:8000/search?q=what+is+docker&k=5"
```

### Option B — Local Python
```bash
python3 -m venv venv && source venv/bin/activate
pip install -r requirements.txt
bash scripts/run_all.sh          # builds everything, runs eval + tests
uvicorn api.main:app --reload
```

### Using the real MS MARCO corpus (needs internet, run on your own machine)
```bash
bash scripts/run_all.sh msmarco
```

## Project structure

```
config.py                  central tunable constants (k_rrf, chunk size, model names, ...)
common/
  tokenizer.py              shared BM25 tokenizer (identical at index- and query-time)
  bm25_lite.py               offline BM25 fallback (see "Honest limitations")
  embedding_lite.py          offline embedding fallback
  vector_store_lite.py       offline vector store fallback
  cross_encoder_lite.py      offline reranker fallback
data/
  prepare_corpus.py         chunking + doc_id assignment; MS MARCO or synthetic corpus
indexing/
  build_bm25.py              builds the sparse index
  build_vector_index.py      embeds + builds the vector index
retrieval/
  base.py                    the Retriever interface every retriever implements
  bm25_retriever.py / vector_retriever.py
  fusion.py                  parallel retrieval + Reciprocal Rank Fusion
rerank/
  cross_encoder.py            cross-encoder reranking stage
api/
  search_service.py          framework-independent search logic (unit tested directly)
  main.py / schemas.py        thin FastAPI wrapper
eval/
  metrics.py                  NDCG@k (tested against hand-computed values)
  build_synthetic_qrels.py    offline query set + relevance judgments
  evaluate.py                  the BM25/dense/fused/reranked comparison table
tests/                       one test file per stage, 33 tests total
scripts/run_all.sh           one-command pipeline runner
Dockerfile / docker-compose.yml / requirements.txt
```

## How this was built (and how it was verified)

Built in 7 sequential steps, each one actually run and tested before
moving to the next — not written speculatively:

1. **Data ingestion + chunking** — verified doc_id uniqueness (the join key every later stage relies on) and chunk-overlap correctness on both short and long text.
2. **BM25 index** — built the index, ran real queries, and **caught a real bug**: a stopword coincidentally shared a content word's document frequency on the small corpus, causing a wrong top result. Fixed with stopword filtering, added a regression test.
3. **Vector index + RRF fusion** — same category of bug found and fixed in the embedding fallback (SVD component dilution from unfiltered stopwords), then verified both retrievers combine correctly via fusion, including a graceful-degradation test for when one retriever returns nothing.
4. **Cross-encoder reranking** — verified with an adversarial test: a fused list where the correct answer was deliberately ranked last, confirming the reranker actually re-sorts rather than passing through its input order.
5. **API layer** — the actual search logic (`search_service.run_search`) was pulled out of the FastAPI routes specifically so it could be unit tested directly, without needing a running server.
6. **Evaluation harness** — NDCG@k tested against hand-computed values before trusting it to score anything; ran the full 4-way comparison and found (and reported honestly, see below) a ceiling effect in the synthetic eval.
7. **Packaging** — this file, `Dockerfile`, `requirements.txt`.

**33/33 tests pass.** Run them yourself: `for f in tests/test_*.py; do python3 "$f"; done`

## Honest limitations — read this before putting numbers on a resume

This project was developed in a network-isolated sandbox that couldn't
`pip install` `rank_bm25`, `lancedb`, `sentence-transformers`, `fastapi`,
or download any pretrained model weights. Rather than write untested code,
every module that needs one of these **tries the real library first and
only falls back to a hand-written, dependency-free stand-in if the import
fails** — printing a warning when it does. This let every stage actually
be built, run, and tested end-to-end, just with weaker substitute
components in three places:

| Real component | Offline fallback used here | What's lost |
|---|---|---|
| `rank_bm25` | `common/bm25_lite.py` — hand-written Okapi BM25 | Nothing algorithmic; less battle-tested on edge cases than the real library |
| `sentence-transformers` embeddings | `common/embedding_lite.py` — TF-IDF + SVD | **Not semantic.** Only captures word co-occurrence within this corpus, no learned meaning. This is the most important limitation to understand. |
| `sentence-transformers` CrossEncoder | `common/cross_encoder_lite.py` — IDF-weighted term overlap | No joint attention over query+passage, just lexical overlap |
| `lancedb` | `common/vector_store_lite.py` — brute-force cosine search | No ANN index, doesn't scale past small corpora |
| MS MARCO corpus | 60-document synthetic corpus, 6 topics | Not a real IR benchmark; the eval run hits a ceiling (NDCG@10 = 1.0 for every config — see `eval/evaluate.py`'s docstring) |

**Every fallback is a one-line swap, not a rewrite:** `pip install -r
requirements.txt` on your own machine, and every module's `try: import
<real library>` branch takes over automatically — no code changes needed.

**For your resume:** the architecture, the fusion algorithm, the API
design, and the evaluation methodology are all real and correctly
implemented — that's the actual engineering content of this project. The
NDCG numbers currently in `data/storage/eval_results.json` are not
resume-worthy as-is (ceiling effect on toy data); re-run `bash
scripts/run_all.sh msmarco` on a machine with internet to get real
numbers before quoting any NDCG figure.

## Design decisions worth knowing (for an interview)

- **RRF over score normalization**: BM25 and cosine similarity live on incompatible scales; converting to rank sidesteps that instead of a fragile per-query min-max normalization.
- **Cross-encoder only on top-50**: it's O(k) forward passes (joint attention means no precomputation is possible), so it only ever touches the fused shortlist, never the full corpus — this is the entire reason for the two-stage design.
- **Index building is offline, never inside a request handler or on container startup** — keeps API latency predictable and decouples "is the API up" from "did an embedding job finish."
- **`search_service.run_search` has zero FastAPI/Pydantic dependency** — lets the actual ranking logic be unit tested without a running server.
- **doc_id is the single join key** across BM25, the vector index, and eval qrels — assigned once in `data/prepare_corpus.py`, trusted everywhere else.
