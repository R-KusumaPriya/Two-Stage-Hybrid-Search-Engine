import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from retrieval.base import ScoredDoc
from retrieval.fusion import reciprocal_rank_fusion


def test_doc_in_both_lists_outranks_doc_in_one():
    bm25_list = [ScoredDoc("A", 10.0), ScoredDoc("B", 8.0)]
    vector_list = [ScoredDoc("A", 0.9), ScoredDoc("C", 0.8)]
    fused = reciprocal_rank_fusion({"bm25": bm25_list, "vector": vector_list})
    ranked_ids = [r.doc_id for r in fused]
    assert ranked_ids[0] == "A", "doc present in both lists must rank first"
    assert set(ranked_ids) == {"A", "B", "C"}, "fusion must not drop or invent docs"


def test_fusion_degrades_gracefully_when_one_retriever_empty():
    bm25_list = [ScoredDoc("A", 10.0), ScoredDoc("B", 8.0)]
    vector_list = []  # simulate a vector backend outage / empty index
    fused = reciprocal_rank_fusion({"bm25": bm25_list, "vector": vector_list})
    assert [r.doc_id for r in fused] == ["A", "B"]


def test_fusion_with_all_empty_returns_empty():
    fused = reciprocal_rank_fusion({"bm25": [], "vector": []})
    assert fused == []


def test_rrf_score_is_monotonic_with_rank():
    bm25_list = [ScoredDoc("A", 10.0), ScoredDoc("B", 8.0), ScoredDoc("C", 1.0)]
    fused = reciprocal_rank_fusion({"bm25": bm25_list})
    scores = [r.rrf_score for r in fused]
    assert scores == sorted(scores, reverse=True)


def test_per_retriever_rank_is_tracked_for_debugging():
    bm25_list = [ScoredDoc("A", 10.0)]
    vector_list = [ScoredDoc("B", 0.9), ScoredDoc("A", 0.5)]
    fused = reciprocal_rank_fusion({"bm25": bm25_list, "vector": vector_list})
    a = next(r for r in fused if r.doc_id == "A")
    assert a.per_retriever_rank == {"bm25": 1, "vector": 2}


def test_k_rrf_changes_relative_weighting():
    # with a small k_rrf, rank differences matter more (steeper decay)
    bm25_list = [ScoredDoc("A", 10.0), ScoredDoc("B", 9.0)]
    fused_small_k = reciprocal_rank_fusion({"bm25": bm25_list}, k_rrf=1)
    fused_large_k = reciprocal_rank_fusion({"bm25": bm25_list}, k_rrf=1000)
    gap_small_k = fused_small_k[0].rrf_score - fused_small_k[1].rrf_score
    gap_large_k = fused_large_k[0].rrf_score - fused_large_k[1].rrf_score
    assert gap_small_k > gap_large_k


if __name__ == "__main__":
    import inspect
    tests = [f for name, f in list(globals().items()) if name.startswith("test_")]
    passed = 0
    for t in tests:
        t()
        passed += 1
        print(f"PASS: {t.__name__}")
    print(f"\n{passed}/{len(tests)} tests passed")
