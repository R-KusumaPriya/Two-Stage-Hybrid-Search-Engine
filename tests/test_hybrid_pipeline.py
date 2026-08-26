"""
Integration test for the full hybrid pipeline: BM25 + vector retrieval run
in parallel, fused with RRF. Requires both indexes to already be built:
    python3 indexing/build_bm25.py
    python3 indexing/build_vector_index.py
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from retrieval.bm25_retriever import BM25Retriever
from retrieval.vector_retriever import VectorRetriever
from retrieval.fusion import parallel_retrieve, reciprocal_rank_fusion
from config import DATA_DIR

QUERIES = {
    "What is Python programming language?": "python",
    "How does TCP ensure reliable delivery?": "networking",
    "What is Docker used for?": "docker",
    "What guarantees do relational databases provide?": "databases",
    "What are dense vector embeddings used for?": "embeddings",
    "How do information retrieval systems rank documents?": "search",
}


def _topic_of(doc_id: str, source_topic: dict) -> str:
    return source_topic[doc_id.rsplit("_", 1)[0]]


def test_fused_results_match_expected_topic_for_all_queries():
    bm25 = BM25Retriever()
    vector = VectorRetriever()
    source_topic = json.loads((DATA_DIR / "corpus_topics.json").read_text())

    for query, expected_topic in QUERIES.items():
        results, _ = parallel_retrieve([bm25, vector], query, k=20)
        fused = reciprocal_rank_fusion(results)
        assert fused, f"fusion returned nothing for {query!r}"
        actual = _topic_of(fused[0].doc_id, source_topic)
        assert actual == expected_topic, (
            f"query {query!r}: expected topic {expected_topic!r}, "
            f"fused top result was {actual!r}"
        )


def test_both_retrievers_contribute_independently():
    """Sanity check that fusion isn't accidentally just reflecting one
    retriever -- both BM25 and vector should return SOME candidates for a
    normal query (they need not agree on ranking, just both participate)."""
    bm25 = BM25Retriever()
    vector = VectorRetriever()
    results, _ = parallel_retrieve(
        [bm25, vector], "What is Python programming language?", k=20
    )
    assert len(results["bm25"]) > 0
    assert len(results["vector"]) > 0


def test_latency_is_tracked_per_retriever():
    bm25 = BM25Retriever()
    vector = VectorRetriever()
    _, latencies = parallel_retrieve([bm25, vector], "python programming", k=10)
    assert set(latencies.keys()) == {"bm25", "vector"}
    assert all(v >= 0 for v in latencies.values())


if __name__ == "__main__":
    tests = [f for name, f in list(globals().items()) if name.startswith("test_")]
    passed = 0
    for t in tests:
        t()
        passed += 1
        print(f"PASS: {t.__name__}")
    print(f"\n{passed}/{len(tests)} tests passed")
