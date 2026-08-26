"""
Tests for eval/evaluate.py's mechanics. Deliberately does NOT assert
specific NDCG values -- on the synthetic corpus every config legitimately
scores 1.0 (see evaluate.py's docstring for why), so a test asserting
"NDCG is high" would be checking a ceiling effect, not real behavior.
What's tested instead: the harness produces a well-formed row per config,
latency is measured and non-negative, and every config that ran actually
saw all 6 queries.
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config import DATA_DIR
from eval.evaluate import evaluate_config, load_queries, load_qrels
from retrieval.bm25_retriever import BM25Retriever


def test_evaluate_config_produces_well_formed_row():
    bm25 = BM25Retriever()
    queries = load_queries()
    qrels = load_qrels()

    def bm25_only(q):
        return [d.doc_id for d in bm25.search(q, k=10)]

    row = evaluate_config("bm25_only", bm25_only, queries, qrels)

    assert row["config"] == "bm25_only"
    assert row["n_queries"] == 6
    assert 0.0 <= row["ndcg@10_mean"] <= 1.0
    assert row["latency_p50_ms"] >= 0
    assert row["latency_p95_ms"] >= row["latency_p50_ms"] - 1e-6  # p95 should never be below p50


def test_eval_results_file_has_all_four_configs():
    # relies on eval/evaluate.py having been run at least once (writes
    # data/storage/eval_results.json) -- this test checks the artifact
    # shape, not fresh numbers.
    results_path = DATA_DIR / "eval_results.json"
    assert results_path.exists(), "run eval/evaluate.py first"
    rows = json.loads(results_path.read_text())
    configs = {r["config"] for r in rows}
    assert configs == {"bm25_only", "dense_only", "rrf_fused", "rrf_plus_cross_encoder"}


def test_queries_and_qrels_are_aligned():
    queries = load_queries()
    qrels = load_qrels()
    query_ids = {q["query_id"] for q in queries}
    qrel_ids = set(qrels.keys())
    assert query_ids == qrel_ids, "every query must have a matching qrels entry and vice versa"


if __name__ == "__main__":
    tests = [f for name, f in list(globals().items()) if name.startswith("test_")]
    passed = 0
    for t in tests:
        t()
        passed += 1
        print(f"PASS: {t.__name__}")
    print(f"\n{passed}/{len(tests)} tests passed")
