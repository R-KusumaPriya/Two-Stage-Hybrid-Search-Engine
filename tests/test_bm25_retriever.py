"""
Tests for the BM25 index + retriever. Includes a regression test for a
real bug found while building this project: on a small corpus, a stopword
can coincidentally share a content word's document frequency and win on
raw term-frequency, surfacing the wrong topic entirely. Fixed by adding
stopword filtering to common/tokenizer.py -- this test guards against that
regression if the stopword list is ever trimmed carelessly.

Requires the BM25 index to already be built:
    python3 indexing/build_bm25.py
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from retrieval.bm25_retriever import BM25Retriever
from config import DATA_DIR


def _topic_of_top_result(retriever, query, source_topic):
    results = retriever.search(query, k=3)
    assert results, f"expected at least one result for {query!r}"
    top_source_id = results[0].doc_id.rsplit("_", 1)[0]
    return source_topic[top_source_id]


def test_bm25_ranks_correct_topic_for_each_query():
    retriever = BM25Retriever()
    source_topic = json.loads((DATA_DIR / "corpus_topics.json").read_text())

    queries = {
        "What is Python programming language?": "python",
        "How does TCP ensure reliable delivery?": "networking",
        "What is Docker used for?": "docker",
        "What guarantees do relational databases provide?": "databases",
        "What are dense vector embeddings used for?": "embeddings",
        "How do information retrieval systems rank documents?": "search",
    }
    for query, expected_topic in queries.items():
        actual = _topic_of_top_result(retriever, query, source_topic)
        assert actual == expected_topic, (
            f"query {query!r} expected topic {expected_topic!r}, got {actual!r} -- "
            f"possible stopword/tokenizer regression, see module docstring"
        )


def test_bm25_empty_query_returns_no_results():
    retriever = BM25Retriever()
    assert retriever.search("", k=5) == []
    assert retriever.search("   ", k=5) == []


def test_bm25_nonsense_query_degrades_gracefully():
    retriever = BM25Retriever()
    # a query with zero corpus overlap should return [] rather than raising
    # or returning arbitrary garbage
    results = retriever.search("zzxxqq nonexistent gibberish", k=5)
    assert results == []


def test_bm25_scores_are_sorted_descending():
    retriever = BM25Retriever()
    results = retriever.search("python programming language", k=10)
    scores = [r.score for r in results]
    assert scores == sorted(scores, reverse=True)


if __name__ == "__main__":
    tests = [f for name, f in list(globals().items()) if name.startswith("test_")]
    passed = 0
    for t in tests:
        t()
        passed += 1
        print(f"PASS: {t.__name__}")
    print(f"\n{passed}/{len(tests)} tests passed")
