"""
Tests for api/search_service.run_search() -- the actual pipeline logic
behind the /search endpoint, tested directly without needing FastAPI
running. Requires BM25 + vector indexes already built.
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from api.search_service import run_search
from retrieval.bm25_retriever import BM25Retriever
from retrieval.vector_retriever import VectorRetriever
from rerank.cross_encoder import CrossEncoderReranker
from config import DATA_DIR, RETRIEVER_TOP_K, RERANK_CANDIDATE_COUNT


def _topic_of(doc_id, source_topic):
    return source_topic[doc_id.rsplit("_", 1)[0]]


def test_run_search_returns_correct_topic_with_rerank():
    bm25 = BM25Retriever()
    vector = VectorRetriever()
    reranker = CrossEncoderReranker()
    source_topic = json.loads((DATA_DIR / "corpus_topics.json").read_text())

    outcome = run_search(
        retrievers=[bm25, vector], reranker=reranker,
        query="What is Docker used for?", k=5, rerank=True,
        retriever_top_k=RETRIEVER_TOP_K, rerank_candidate_count=RERANK_CANDIDATE_COUNT,
    )
    assert outcome.reranked is True
    assert len(outcome.results) == 5
    assert _topic_of(outcome.results[0].doc_id, source_topic) == "docker"


def test_run_search_without_rerank_still_works():
    bm25 = BM25Retriever()
    vector = VectorRetriever()

    outcome = run_search(
        retrievers=[bm25, vector], reranker=None,
        query="What is Docker used for?", k=5, rerank=False,
        retriever_top_k=RETRIEVER_TOP_K, rerank_candidate_count=RERANK_CANDIDATE_COUNT,
    )
    assert outcome.reranked is False
    assert outcome.latency_ms["rerank_ms"] == 0.0


def test_run_search_respects_k():
    bm25 = BM25Retriever()
    vector = VectorRetriever()
    outcome = run_search(
        retrievers=[bm25, vector], reranker=None,
        query="python", k=2, rerank=False,
        retriever_top_k=RETRIEVER_TOP_K, rerank_candidate_count=RERANK_CANDIDATE_COUNT,
    )
    assert len(outcome.results) == 2


def test_run_search_empty_query_raises_value_error():
    bm25 = BM25Retriever()
    try:
        run_search(retrievers=[bm25], reranker=None, query="   ", k=5,
                    rerank=False, retriever_top_k=10, rerank_candidate_count=10)
        assert False, "expected ValueError for empty query"
    except ValueError:
        pass


def test_run_search_no_retrievers_raises_runtime_error():
    try:
        run_search(retrievers=[], reranker=None, query="python", k=5,
                    rerank=False, retriever_top_k=10, rerank_candidate_count=10)
        assert False, "expected RuntimeError when no retrievers loaded"
    except RuntimeError:
        pass


def test_run_search_latency_breakdown_has_all_stages():
    bm25 = BM25Retriever()
    vector = VectorRetriever()
    reranker = CrossEncoderReranker()
    outcome = run_search(
        retrievers=[bm25, vector], reranker=reranker,
        query="python", k=5, rerank=True,
        retriever_top_k=RETRIEVER_TOP_K, rerank_candidate_count=RERANK_CANDIDATE_COUNT,
    )
    for key in ("bm25", "vector", "fusion_ms", "rerank_ms", "total_ms"):
        assert key in outcome.latency_ms, f"missing latency key: {key}"


if __name__ == "__main__":
    tests = [f for name, f in list(globals().items()) if name.startswith("test_")]
    passed = 0
    for t in tests:
        t()
        passed += 1
        print(f"PASS: {t.__name__}")
    print(f"\n{passed}/{len(tests)} tests passed")
