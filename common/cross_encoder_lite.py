"""
A dependency-free stand-in for a neural cross-encoder.

HONESTY NOTE, more important here than for the earlier fallbacks: a real
cross-encoder (ms-marco-MiniLM-L-6-v2) jointly encodes (query, passage)
through a transformer's attention layers, letting every query token attend
to every passage token -- it can catch paraphrase, negation, and word
order effects that no lexical method can. What follows is NOT that. It is
an IDF-weighted term-overlap score: for each candidate passage, sum the
IDF (rarity) of every query term that also appears in the passage,
normalized by passage length. This still qualifies as "joint" in the
loose sense that the score depends on the (query, passage) PAIR rather
than on precomputed independent embeddings (which is the actual
architectural property that matters for the two-stage design -- see
cross_encoder.py's docstring) -- but it has none of a real cross-encoder's
ability to understand meaning beyond shared vocabulary.

Why IDF-over-the-candidate-pool rather than IDF-over-the-whole-corpus: a
real cross-encoder has no dependency on corpus-wide statistics at all
(its "knowledge" is baked into pretrained weights), so this fallback
shouldn't quietly depend on the corpus either -- computing IDF fresh from
just the ~50 candidates being reranked keeps this stateless per-call, the
same way a real cross-encoder is a stateless forward pass with no index
lookup involved.

On your own machine:
    pip install sentence-transformers
and rerank/cross_encoder.py will automatically prefer the real model --
this file is a safety net, not the recommended path.
"""
import math
from collections import Counter

from common.tokenizer import tokenize


class LiteCrossEncoder:
    def predict(self, pairs: list[tuple[str, str]], batch_size: int = 32) -> list[float]:
        """pairs: list of (query, passage_text). Returns one score per
        pair, higher = more relevant. batch_size is accepted but unused --
        this fallback has no GPU batching to do; kept for interface
        compatibility with sentence_transformers.CrossEncoder.predict()."""
        passages_tokens = [tokenize(p) for _, p in pairs]

        # document frequency of each term ACROSS THIS CANDIDATE POOL ONLY
        df = Counter()
        for tokens in passages_tokens:
            for term in set(tokens):
                df[term] += 1
        n = len(pairs)

        scores = []
        for (query, _), p_tokens in zip(pairs, passages_tokens):
            q_tokens = set(tokenize(query))
            p_counter = Counter(p_tokens)
            score = 0.0
            for term in q_tokens:
                if term not in p_counter:
                    continue
                idf = math.log((n - df[term] + 0.5) / (df[term] + 0.5) + 1)
                score += idf * p_counter[term]
            length_norm = math.log(1 + len(p_tokens)) if p_tokens else 1.0
            scores.append(score / length_norm if length_norm else 0.0)
        return scores
