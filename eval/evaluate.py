"""
Evaluation harness: computes NDCG@10 for four configurations --
BM25-only, dense-only, RRF-fused, RRF+cross-encoder -- against a qrels
file, plus P50/P95 latency per configuration.

This table is the actual deliverable that justifies the "two-stage"
architecture: without it this project is a pipeline; with it, it's an
experiment with a conclusion ("cross-encoder adds +X ms for +Y NDCG").

KNOWN LIMITATION OF THE OFFLINE/SYNTHETIC RUN (read before trusting the
numbers this produces in this environment): on the 6-topic synthetic
corpus with topic-aligned queries, every configuration scores NDCG@10 =
1.0 -- there's no room for one method to beat another when every method
gets a clean, unambiguous query perfectly right. On top of that, the
offline dense-retrieval fallback (TfidfSvdEmbedder, see
common/embedding_lite.py) is still fundamentally a lexical method, so it
cannot demonstrate real dense retrieval's actual advantage (catching a
paraphrased query with no shared vocabulary) even on harder queries.
The LATENCY numbers from the offline run are still real and meaningful
(each added stage costs more, in the expected order). The NDCG numbers
only become meaningful once this is pointed at (a) a real, larger corpus
with genuinely ambiguous queries and (b) a real embedding model -- both
require running this on a machine with internet access, not this sandbox.

Real usage: point QUERIES_PATH / QRELS_PATH at MS MARCO's official dev
qrels (BeIR/msmarco ships qrels in the standard TREC format: query_id,
0, doc_id, relevance -- convert to the same {query_id: {doc_id: rel}}
JSON shape used here). This script's logic doesn't care where the qrels
came from.
"""
import json
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config import DATA_DIR
from eval.metrics import ndcg_at_k
from retrieval.bm25_retriever import BM25Retriever
from retrieval.vector_retriever import VectorRetriever
from retrieval.fusion import parallel_retrieve, reciprocal_rank_fusion
from rerank.cross_encoder import CrossEncoderReranker

QUERIES_PATH = DATA_DIR / "queries.jsonl"
QRELS_PATH = DATA_DIR / "qrels.json"


def load_queries():
    return [json.loads(l) for l in open(QUERIES_PATH)]


def load_qrels():
    return json.loads(QRELS_PATH.read_text())


def evaluate_config(name, run_fn, queries, qrels, k=10):
    ndcgs, latencies = [], []
    for q in queries:
        qid, text = q["query_id"], q["text"]
        rels_for_query = qrels.get(qid, {})
        if not rels_for_query:
            continue
        t0 = time.perf_counter()
        ranked_doc_ids = run_fn(text)
        latencies.append((time.perf_counter() - t0) * 1000)

        ranked_relevances = [rels_for_query.get(d, 0) for d in ranked_doc_ids[:k]]
        ideal_relevances = list(rels_for_query.values())
        ndcgs.append(ndcg_at_k(ranked_relevances, ideal_relevances, k=k))

    return {
        "config": name,
        "n_queries": len(ndcgs),
        "ndcg@10_mean": round(statistics.mean(ndcgs), 4) if ndcgs else 0.0,
        "latency_p50_ms": round(statistics.median(latencies), 2) if latencies else 0.0,
        "latency_p95_ms": round(sorted(latencies)[int(0.95 * len(latencies))], 2)
        if len(latencies) >= 2 else (latencies[0] if latencies else 0.0),
    }


def main():
    queries = load_queries()
    qrels = load_qrels()

    bm25 = BM25Retriever()
    vector = VectorRetriever()
    reranker = CrossEncoderReranker()

    def bm25_only(q):
        return [d.doc_id for d in bm25.search(q, k=10)]

    def dense_only(q):
        return [d.doc_id for d in vector.search(q, k=10)]

    def rrf_fused(q):
        results, _ = parallel_retrieve([bm25, vector], q)
        return [r.doc_id for r in reciprocal_rank_fusion(results)]

    def rrf_plus_rerank(q):
        results, _ = parallel_retrieve([bm25, vector], q)
        fused = reciprocal_rank_fusion(results)
        reranked = reranker.rerank(q, fused)
        return [r.doc_id for r in reranked]

    configs = [
        ("bm25_only", bm25_only),
        ("dense_only", dense_only),
        ("rrf_fused", rrf_fused),
        ("rrf_plus_cross_encoder", rrf_plus_rerank),
    ]

    rows = [evaluate_config(name, fn, queries, qrels) for name, fn in configs]

    header = f"{'config':<24}{'n_queries':>10}{'ndcg@10':>10}{'p50_ms':>10}{'p95_ms':>10}"
    print(header)
    print("-" * len(header))
    for r in rows:
        print(f"{r['config']:<24}{r['n_queries']:>10}{r['ndcg@10_mean']:>10}"
              f"{r['latency_p50_ms']:>10}{r['latency_p95_ms']:>10}")

    out_path = DATA_DIR / "eval_results.json"
    out_path.write_text(json.dumps(rows, indent=2))
    print(f"\nWrote results -> {out_path}")


if __name__ == "__main__":
    main()
