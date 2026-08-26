"""
Reciprocal Rank Fusion (RRF).

    score(d) = sum over retrievers i of  1 / (k_rrf + rank_i(d))

where rank_i(d) is the 1-indexed rank of document d in retriever i's
result list (documents not returned by a retriever contribute 0 from it).

Why rank-based fusion and not score-based fusion: BM25 scores are unbounded
term-frequency statistics and cosine similarities live in [-1, 1] (or [0,1]
after normalization) -- these are not the same scale, and normalizing them
independently (e.g. min-max per query) and summing is a common but wrong
shortcut, because the "shape" of each score distribution differs by query
and retriever in ways that a per-query min-max doesn't fix. Converting to
rank first sidesteps the scale problem entirely: rank is always a small
integer regardless of what scoring function produced it.

k_rrf (default 60) damps the influence of very-top ranks so that rank 1 vs
rank 2 doesn't dominate the fused score disproportionately; 60 is the
value used in the original Cormack et al. 2009 RRF paper and works well
as a default without retuning.
"""
import asyncio
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config import RRF_K, RETRIEVER_TOP_K
from retrieval.base import Retriever, ScoredDoc


@dataclass
class FusedResult:
    doc_id: str
    rrf_score: float
    text: str | None
    per_retriever_rank: dict = field(default_factory=dict)


def reciprocal_rank_fusion(
    ranked_lists: dict[str, list[ScoredDoc]], k_rrf: int = RRF_K
) -> list[FusedResult]:
    """ranked_lists: {retriever_name: [ScoredDoc, ...]} already sorted best-first.
    Returns fused results sorted best-first, deduped by doc_id."""
    scores: dict[str, float] = {}
    texts: dict[str, str] = {}
    per_retriever_rank: dict[str, dict] = {}

    for retriever_name, docs in ranked_lists.items():
        for rank, doc in enumerate(docs, start=1):  # 1-indexed rank
            scores[doc.doc_id] = scores.get(doc.doc_id, 0.0) + 1.0 / (k_rrf + rank)
            per_retriever_rank.setdefault(doc.doc_id, {})[retriever_name] = rank
            if doc.text and doc.doc_id not in texts:
                texts[doc.doc_id] = doc.text

    fused = [
        FusedResult(
            doc_id=doc_id,
            rrf_score=score,
            text=texts.get(doc_id),
            per_retriever_rank=per_retriever_rank.get(doc_id, {}),
        )
        for doc_id, score in scores.items()
    ]
    fused.sort(key=lambda r: r.rrf_score, reverse=True)
    return fused


def parallel_retrieve(
    retrievers: list[Retriever], query: str, k: int = RETRIEVER_TOP_K
) -> tuple[dict[str, list[ScoredDoc]], dict[str, float]]:
    """Run all retrievers concurrently via a thread pool (BM25 is CPU-bound,
    vector search may be I/O-bound depending on the DB backend -- a thread
    pool covers both reasonably without needing separate async drivers).

    Returns (results_by_retriever, latency_ms_by_retriever). Any retriever
    that raises is logged and treated as returning [] -- fusion degrades
    gracefully rather than failing the whole request because one backend
    hiccuped.
    """
    results: dict[str, list[ScoredDoc]] = {}
    latencies: dict[str, float] = {}

    def _run(retriever: Retriever):
        t0 = time.perf_counter()
        try:
            docs = retriever.search(query, k)
        except Exception as e:  # noqa: BLE001 -- intentional: isolate one retriever's failure
            print(f"[fusion] retriever '{retriever.name}' failed: {e}")
            docs = []
        latency_ms = (time.perf_counter() - t0) * 1000
        return retriever.name, docs, latency_ms

    with ThreadPoolExecutor(max_workers=len(retrievers) or 1) as pool:
        for name, docs, latency_ms in pool.map(_run, retrievers):
            results[name] = docs
            latencies[name] = latency_ms

    return results, latencies
