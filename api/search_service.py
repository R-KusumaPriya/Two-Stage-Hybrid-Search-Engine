"""
The actual search pipeline logic, deliberately kept independent of
FastAPI/Pydantic. api/main.py is a thin HTTP wrapper around run_search()
below -- it parses query params, calls this function, and serializes the
result into the Pydantic response models.

Why split it this way (not just a style preference): request handlers that
mix HTTP concerns (status codes, query param parsing) with business logic
(retrieval, fusion, reranking) are hard to unit test -- you end up needing
a running server just to test a ranking decision. Keeping run_search() as
a plain function means it can be tested directly, which is exactly what
tests/test_search_service.py does.
"""
import time
from dataclasses import dataclass, field


@dataclass
class SearchResult:
    doc_id: str
    score: float
    text: str
    bm25_rank: int | None = None
    vector_rank: int | None = None


@dataclass
class SearchOutcome:
    query: str
    reranked: bool
    k: int
    results: list[SearchResult] = field(default_factory=list)
    latency_ms: dict = field(default_factory=dict)


def run_search(
    retrievers: list,        # list[Retriever], at least one
    reranker,                # CrossEncoderReranker | None
    query: str,
    k: int,
    rerank: bool,
    retriever_top_k: int,
    rerank_candidate_count: int,
) -> SearchOutcome:
    """Pure pipeline logic: parallel retrieve -> RRF fuse -> optional
    rerank -> truncate to k. No HTTP concerns here at all -- the caller
    (api/main.py) is responsible for turning ValueError into a 400, empty
    `retrievers` into a 503, etc.
    """
    from retrieval.fusion import parallel_retrieve, reciprocal_rank_fusion

    if not query or not query.strip():
        raise ValueError("query must not be empty")
    if not retrievers:
        raise RuntimeError("no retrieval indexes loaded")

    t_start = time.perf_counter()
    per_retriever_results, retrieval_latencies = parallel_retrieve(
        retrievers, query, k=retriever_top_k
    )

    t_fuse0 = time.perf_counter()
    fused = reciprocal_rank_fusion(per_retriever_results)
    fusion_ms = (time.perf_counter() - t_fuse0) * 1000

    rerank_ms = 0.0
    did_rerank = False
    if rerank and reranker is not None and fused:
        t_rerank0 = time.perf_counter()
        fused = reranker.rerank(query, fused, top_n=rerank_candidate_count)
        rerank_ms = (time.perf_counter() - t_rerank0) * 1000
        did_rerank = True

    top = fused[:k]
    results = [
        SearchResult(
            doc_id=r.doc_id,
            score=r.rrf_score,
            text=r.text or "",
            bm25_rank=r.per_retriever_rank.get("bm25"),
            vector_rank=r.per_retriever_rank.get("vector"),
        )
        for r in top
    ]

    total_ms = (time.perf_counter() - t_start) * 1000
    latency_ms = {**retrieval_latencies, "fusion_ms": fusion_ms,
                  "rerank_ms": rerank_ms, "total_ms": total_ms}

    return SearchOutcome(query=query, reranked=did_rerank, k=k,
                          results=results, latency_ms=latency_ms)
