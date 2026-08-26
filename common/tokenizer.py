"""
One tokenizer, used everywhere BM25 touches text.

Why this file exists as its own module: if index-time tokenization and
query-time tokenization ever drift apart (e.g. someone lowercases at index
time but not at query time), BM25 recall silently degrades and it's very
hard to debug. Importing this single function from both build_bm25.py and
retrieval/bm25_retriever.py guarantees they can't drift.

Stopword removal: BM25's IDF term is supposed to down-weight common words
automatically, and at real corpus scale (thousands+ documents) it usually
does. At small scale, a stopword can coincidentally have the SAME document
frequency as a real content word (e.g. "is" and "docker" both appearing in
exactly 10/60 chunks of a small synthetic corpus) -- when that happens,
raw term frequency (how many times a word is repeated in one document)
becomes the tiebreaker, and a document that happens to repeat "is" twice
can outscore the document that actually matches the query's real topic
word. This was caught empirically while testing this exact project (see
retrieval/bm25_retriever.py verification), not added speculatively --
filtering a small, standard stopword list removes the failure mode.
"""
import re

_TOKEN_RE = re.compile(r"[A-Za-z0-9]+")

# Small, standard English stopword list -- function words with essentially
# no topical content. Deliberately NOT exhaustive (no NLTK/spaCy dependency
# here, to keep this module dependency-free); extend it if your domain
# surfaces more high-frequency function words in top results.
STOPWORDS = frozenset({
    "a", "an", "the", "is", "are", "was", "were", "be", "been", "being",
    "of", "for", "and", "or", "to", "in", "on", "with", "that", "this",
    "it", "its", "as", "by", "at", "from", "into", "which", "what", "how",
    "does", "do", "did", "not", "no", "so", "such", "than", "then",
})


def tokenize(text: str) -> list[str]:
    """Lowercase, strip punctuation, split on non-alphanumeric runs, drop
    stopwords.

    Deliberately simple otherwise (no stemming/lemmatization) so behavior
    is easy to reason about and reproduce. Swap in a stemmer here later
    ONLY if you re-tokenize the whole corpus at the same time -- never let
    index-time and query-time tokenization diverge.
    """
    return [t for t in _TOKEN_RE.findall(text.lower()) if t not in STOPWORDS]
