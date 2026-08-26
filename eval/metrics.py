"""NDCG@k, standalone and dependency-free."""
import math


def dcg_at_k(relevances: list[float], k: int) -> float:
    return sum(
        rel / math.log2(idx + 2)  # idx is 0-based, rank is idx+1, log2(rank+1)
        for idx, rel in enumerate(relevances[:k])
    )


def ndcg_at_k(ranked_relevances: list[float], ideal_relevances: list[float], k: int = 10) -> float:
    """ranked_relevances: relevance labels in the order the system returned
    them. ideal_relevances: the same labels sorted descending (the best
    possible ordering). Returns 0.0 if the ideal DCG is 0 (no relevant docs
    for this query at all -- undefined score, treated as 0 rather than
    raising, so a batch eval doesn't crash on a query with no judgments)."""
    idcg = dcg_at_k(sorted(ideal_relevances, reverse=True), k)
    if idcg == 0:
        return 0.0
    return dcg_at_k(ranked_relevances, k) / idcg
