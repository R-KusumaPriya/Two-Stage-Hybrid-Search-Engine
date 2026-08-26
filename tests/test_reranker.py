"""
Tests for the reranking stage. The adversarial test constructs a fused
candidate list where the RRF order is deliberately WRONG (the correct-topic
passage isn't first) to prove the reranker actually re-sorts based on
query-passage relevance, rather than just passing through whatever order
it was handed.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from rerank.cross_encoder import CrossEncoderReranker
from retrieval.fusion import FusedResult


def _fused(doc_id, text, rrf_score):
    return FusedResult(doc_id=doc_id, rrf_score=rrf_score, text=text)


def test_rerank_fixes_a_deliberately_wrong_rrf_order():
    query = "How does TCP ensure reliable delivery of data?"
    # Networking passage is genuinely most relevant but placed LAST by RRF
    # on purpose -- if the reranker just preserved input order, this test
    # would fail.
    candidates = [
        _fused("docker_0", "Docker packages an application with its dependencies "
               "into a portable container image for consistent deployment.", 0.05),
        _fused("python_0", "Python is a high level interpreted programming language "
               "with a large standard library.", 0.04),
        _fused("networking_0", "TCP provides reliable ordered delivery of a stream of "
               "bytes between two hosts using acknowledgements and retransmission.", 0.01),
    ]

    reranker = CrossEncoderReranker()
    reranked = reranker.rerank(query, candidates, top_n=10)

    assert reranked[0].doc_id == "networking_0", (
        f"expected the genuinely relevant passage to rank first after reranking, "
        f"got {reranked[0].doc_id} -- reranker may just be preserving input order"
    )


def test_rerank_respects_top_n_truncation():
    query = "python programming"
    candidates = [_fused(f"doc{i}", f"filler passage number {i} about various topics", 0.01)
                  for i in range(20)]
    reranker = CrossEncoderReranker()
    reranked = reranker.rerank(query, candidates, top_n=5)
    assert len(reranked) == 5


def test_rerank_handles_fewer_candidates_than_top_n():
    query = "python programming"
    candidates = [_fused("doc0", "python is great", 0.01)]
    reranker = CrossEncoderReranker()
    reranked = reranker.rerank(query, candidates, top_n=50)
    assert len(reranked) == 1


def test_rerank_empty_candidates_returns_empty():
    reranker = CrossEncoderReranker()
    assert reranker.rerank("anything", [], top_n=50) == []


def test_rerank_raises_on_missing_text():
    query = "python"
    candidates = [FusedResult(doc_id="d1", rrf_score=0.5, text=None)]
    reranker = CrossEncoderReranker()
    try:
        reranker.rerank(query, candidates, top_n=10)
        assert False, "expected ValueError for candidate missing text"
    except ValueError:
        pass


if __name__ == "__main__":
    tests = [f for name, f in list(globals().items()) if name.startswith("test_")]
    passed = 0
    for t in tests:
        t()
        passed += 1
        print(f"PASS: {t.__name__}")
    print(f"\n{passed}/{len(tests)} tests passed")
