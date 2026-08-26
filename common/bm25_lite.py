"""
A minimal, dependency-free Okapi BM25 implementation.

This exists ONLY as a fallback for environments without network access to
`pip install rank_bm25` (like the sandbox this project was verified in).
It implements the same standard Okapi BM25 formula rank_bm25 uses and
exposes the same get_scores(query_tokens) -> array interface, so
indexing/build_bm25.py can use either one interchangeably.

On your own machine, install the real library instead:
    pip install rank_bm25
and indexing/build_bm25.py will automatically prefer it -- this file is a
safety net, not the recommended path. rank_bm25 is more battle-tested
(edge cases around empty documents, alternate BM25 variants like BM25L/
BM25+) and there's no reason to maintain a hand-rolled version once real
network access is available.

Formula (Okapi BM25):
    score(D, Q) = sum over query term q of:
        IDF(q) * ( f(q, D) * (k1 + 1) ) / ( f(q, D) + k1 * (1 - b + b * |D| / avgdl) )

    IDF(q) = ln( (N - n(q) + 0.5) / (n(q) + 0.5) + 1 )
        N     = total number of documents
        n(q)  = number of documents containing term q
        f(q,D)= frequency of term q in document D
        |D|   = length of document D (in tokens)
        avgdl = average document length across the corpus

    k1 (default 1.5) controls term-frequency saturation -- how much extra
    score a term gets for appearing many times in one document (diminishing
    returns). b (default 0.75) controls length normalization -- how much
    longer documents are penalized relative to the corpus average.
    These are the same defaults rank_bm25 and Lucene/Elasticsearch use.
"""
import math
from collections import Counter

import numpy as np


class BM25Okapi:
    def __init__(self, tokenized_corpus: list[list[str]], k1: float = 1.5, b: float = 0.75):
        self.k1 = k1
        self.b = b
        self.corpus_size = len(tokenized_corpus)
        self.doc_lengths = [len(doc) for doc in tokenized_corpus]
        self.avgdl = sum(self.doc_lengths) / self.corpus_size if self.corpus_size else 0.0

        self.doc_freqs: list[Counter] = [Counter(doc) for doc in tokenized_corpus]

        # n(q): number of documents each term appears in
        df = Counter()
        for doc_counter in self.doc_freqs:
            for term in doc_counter.keys():
                df[term] += 1

        self.idf: dict[str, float] = {
            term: math.log((self.corpus_size - freq + 0.5) / (freq + 0.5) + 1)
            for term, freq in df.items()
        }

    def get_scores(self, query_tokens: list[str]) -> np.ndarray:
        scores = np.zeros(self.corpus_size)
        for term in query_tokens:
            if term not in self.idf:
                continue  # term never seen in corpus -- contributes 0, not an error
            idf = self.idf[term]
            for i, doc_counter in enumerate(self.doc_freqs):
                f = doc_counter.get(term, 0)
                if f == 0:
                    continue
                denom = f + self.k1 * (1 - self.b + self.b * self.doc_lengths[i] / self.avgdl)
                scores[i] += idf * (f * (self.k1 + 1)) / denom
        return scores
