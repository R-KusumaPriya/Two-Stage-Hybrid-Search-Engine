import pickle
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config import BM25_INDEX_PATH
from common.tokenizer import tokenize
from retrieval.base import Retriever, ScoredDoc


class BM25Retriever(Retriever):
    name = "bm25"

    def __init__(self, index_path: Path = BM25_INDEX_PATH):
        with open(index_path, "rb") as f:
            blob = pickle.load(f)
        self.bm25 = blob["bm25"]
        self.doc_ids = blob["doc_ids"]
        self.texts = blob["texts"]

    def search(self, query: str, k: int) -> list[ScoredDoc]:
        if not query.strip():
            return []
        tokens = tokenize(query)  # SAME tokenizer as index time -- do not diverge
        scores = self.bm25.get_scores(tokens)
        if len(scores) == 0:
            return []
        top_idx = scores.argsort()[::-1][:k]
        return [
            ScoredDoc(doc_id=self.doc_ids[i], score=float(scores[i]), text=self.texts[i])
            for i in top_idx
            if scores[i] > 0  # a score of 0 means no term overlap at all -- don't pretend it's a match
        ]
