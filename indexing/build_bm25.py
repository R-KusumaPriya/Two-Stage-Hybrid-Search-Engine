"""
Build the BM25 sparse index and pickle it to disk.

Design note: vanilla rank_bm25.BM25Okapi is O(n) per query (it scores every
document) -- fine up to ~100k docs, and it starts to hurt past that. For a
resume project this tradeoff is worth stating explicitly rather than hiding;
a drop-in replacement (bm25s, or Elasticsearch/OpenSearch with a BM25
similarity) is the production answer and swaps in behind the same
Retriever interface with no change to fusion.py.
"""
import pickle
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config import CORPUS_JSONL, BM25_INDEX_PATH
from common.tokenizer import tokenize
from data.prepare_corpus import load_corpus


def build_bm25_index(corpus_path: Path = CORPUS_JSONL, out_path: Path = BM25_INDEX_PATH):
    try:
        from rank_bm25 import BM25Okapi  # the real, battle-tested library
    except ImportError:
        # Fallback for environments without network access to pip install.
        # Same formula, same interface -- see common/bm25_lite.py docstring
        # for why this is a safety net and not the recommended path.
        print("[build_bm25] rank_bm25 not installed -- using common/bm25_lite.py "
              "fallback implementation. On your own machine: pip install rank_bm25")
        from common.bm25_lite import BM25Okapi

    rows = load_corpus(corpus_path)
    doc_ids = [r["doc_id"] for r in rows]
    texts = [r["text"] for r in rows]
    tokenized = [tokenize(t) for t in texts]

    bm25 = BM25Okapi(tokenized)

    with open(out_path, "wb") as f:
        pickle.dump({"bm25": bm25, "doc_ids": doc_ids, "texts": texts}, f)

    print(f"Built BM25 index over {len(doc_ids)} chunks -> {out_path}")


if __name__ == "__main__":
    build_bm25_index()
