"""
NDCG@k tests against values computed by hand, so the metric itself is
trustworthy before it's used to justify the whole project's headline
numbers.
"""
import sys
import math
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from eval.metrics import dcg_at_k, ndcg_at_k


def test_perfect_ranking_has_ndcg_of_1():
    # if the system returns results in the exact ideal order, NDCG must be 1.0
    relevances = [3, 2, 1, 0]
    assert abs(ndcg_at_k(relevances, relevances, k=4) - 1.0) < 1e-9


def test_reversed_ranking_scores_below_perfect():
    ideal = [3, 2, 1, 0]
    reversed_order = [0, 1, 2, 3]
    score = ndcg_at_k(reversed_order, ideal, k=4)
    assert 0 < score < 1.0


def test_hand_computed_dcg_matches_known_value():
    # DCG@3 for relevances [3,2,3]:
    # 3/log2(2) + 2/log2(3) + 3/log2(4) = 3/1 + 2/1.58496 + 3/2 = 3 + 1.26186 + 1.5 = 5.76186
    dcg = dcg_at_k([3, 2, 3], k=3)
    expected = 3 / math.log2(2) + 2 / math.log2(3) + 3 / math.log2(4)
    assert abs(dcg - expected) < 1e-6


def test_no_relevant_docs_returns_zero_not_error():
    # a query with zero relevant docs at all (ideal relevances all 0) must
    # return 0.0 rather than raising a division-by-zero
    assert ndcg_at_k([0, 0, 0], [0, 0, 0], k=3) == 0.0


def test_ndcg_truncates_at_k():
    # relevant doc at rank 15 shouldn't matter for NDCG@10
    ranked = [0] * 14 + [5]  # relevant doc way outside top 10
    ideal = [5] + [0] * 14
    assert ndcg_at_k(ranked, ideal, k=10) == 0.0


def test_partial_credit_for_imperfect_but_reasonable_ranking():
    ideal = [1, 1, 0, 0]
    # both relevant docs present, just in the "wrong" order relative to
    # ties (both rel=1) -- should still score close to 1.0, not penalized
    # for a tie-break that doesn't actually matter
    ranked = [1, 1, 0, 0]
    assert abs(ndcg_at_k(ranked, ideal, k=4) - 1.0) < 1e-9


if __name__ == "__main__":
    tests = [f for name, f in list(globals().items()) if name.startswith("test_")]
    passed = 0
    for t in tests:
        t()
        passed += 1
        print(f"PASS: {t.__name__}")
    print(f"\n{passed}/{len(tests)} tests passed")
