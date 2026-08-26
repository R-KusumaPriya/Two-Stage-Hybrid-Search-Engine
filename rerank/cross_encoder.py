"""
Cross-encoder re-ranking.

Unlike the bi-encoder used for dense retrieval (which embeds query and
passage independently, so passage embeddings can be precomputed once), a
cross-encoder scores a (query, passage) pair jointly through a single
forward pass. That joint attention is what makes it more accurate, but it
also means there is no precomputation possible -- it's fundamentally O(k)
forward passes at query time, one per candidate. This is exactly why it
only ever runs on the top-k fused candidates (default 50), never the full
corpus: that's the whole point of the two-stage design. Stage 1 (BM25 +
vector + RRF) is cheap and casts a wide net; stage 2 (cross-encoder) is
expensive and precise, applied only to the shortlist stage 1 produced.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config import CROSS_ENCODER_MODEL_NAME, RERANK_CANDIDATE_COUNT
from retrieval.fusion import FusedResult


class CrossEncoderReranker:
    def __init__(self, model_name: str = CROSS_ENCODER_MODEL_NAME):
        try:
            from sentence_transformers import CrossEncoder
            self.model = CrossEncoder(model_name)
        except ImportError:
            # Fallback for environments without network access to download
            # the real model. See common/cross_encoder_lite.py's docstring
            # for exactly what this trades away -- it is NOT a neural
            # model and should not be described as one.
            print("[cross_encoder] sentence-transformers not installed -- "
                  "using common/cross_encoder_lite.py fallback. "
                  "On your own machine: pip install sentence-transformers")
            from common.cross_encoder_lite import LiteCrossEncoder
            self.model = LiteCrossEncoder()

    def rerank(
        self, query: str, candidates: list[FusedResult],
        top_n: int = RERANK_CANDIDATE_COUNT,
    ) -> list[FusedResult]:
        """Re-scores the top_n fused candidates and returns them re-sorted.
        Handles the case where len(candidates) < top_n (small corpora /
        sparse queries) by just using what's available.
        """
        pool = candidates[:top_n]
        if not pool:
            return []

        missing_text = [c.doc_id for c in pool if not c.text]
        if missing_text:
            # Fusion should already attach text from whichever retriever
            # had it; if both retrievers omitted it for some doc, that's a
            # data problem upstream, not something to paper over silently.
            raise ValueError(f"Candidates missing text, cannot rerank: {missing_text[:5]}")

        pairs = [(query, c.text) for c in pool]
        scores = self.model.predict(pairs, batch_size=32)

        for c, s in zip(pool, scores):
            c.rrf_score = float(s)  # overwrite with cross-encoder score for final sort
        pool.sort(key=lambda c: c.rrf_score, reverse=True)
        return pool
