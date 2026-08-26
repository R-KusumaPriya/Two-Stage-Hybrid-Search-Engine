import pickle
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config import VECTOR_DB_PATH, VECTOR_TABLE_NAME, EMBEDDING_MODEL_NAME
from retrieval.base import Retriever, ScoredDoc


class VectorRetriever(Retriever):
    name = "vector"

    def __init__(self, db_path: Path = VECTOR_DB_PATH, table_name: str = VECTOR_TABLE_NAME,
                 model_name: str = EMBEDDING_MODEL_NAME):
        try:
            import lancedb
            from sentence_transformers import SentenceTransformer
            self.db = lancedb.connect(str(db_path))
            self.table = self.db.open_table(table_name)
            self.model = SentenceTransformer(model_name)
        except ImportError:
            # Must match indexing/build_vector_index.py's fallback exactly,
            # including loading the SAME fitted embedder object -- a fresh
            # TfidfSvdEmbedder() would have different TF-IDF vocabulary and
            # SVD components than the one the index was built with, which
            # would silently make every query vector meaningless.
            from config import INDEX_DIR
            from common import vector_store_lite as lancedb
            print("[vector_retriever] sentence-transformers/lancedb not installed -- "
                  "using offline fallback (see build_vector_index.py)")
            self.db = lancedb.connect(str(db_path))
            self.table = self.db.open_table(table_name)
            with open(INDEX_DIR / "embedder_lite.pkl", "rb") as f:
                self.model = pickle.load(f)

    def search(self, query: str, k: int) -> list[ScoredDoc]:
        if not query.strip():
            return []
        q_emb = self.model.encode([query], normalize_embeddings=True)[0]
        results = self.table.search(q_emb).limit(k).to_list()
        return [
            # Both the real LanceDB path and the fallback return _distance
            # (lower = better) for cosine on normalized vectors; convert to
            # a similarity-style score so higher-is-better holds
            # consistently across all retrievers.
            ScoredDoc(doc_id=r["doc_id"], score=1.0 - float(r["_distance"]), text=r["text"])
            for r in results
        ]
