"""
Build the dense vector index: embed every chunk, store in LanceDB with
doc_id as payload so it can be joined back to BM25 and eval qrels.

Design note: text is NOT duplicated into the vector store as a second
source of truth -- we store doc_id + text together here purely so the
retriever can return text cheaply without a second lookup, but corpus.jsonl
(written by data/prepare_corpus.py) remains the canonical source. If they
ever disagree, corpus.jsonl wins; re-run this script.
"""
import pickle
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config import (
    CORPUS_JSONL, VECTOR_DB_PATH, VECTOR_TABLE_NAME,
    EMBEDDING_MODEL_NAME, INDEX_DIR,
)
from data.prepare_corpus import load_corpus

EMBEDDER_LITE_PATH = INDEX_DIR / "embedder_lite.pkl"


def build_vector_index(corpus_path: Path = CORPUS_JSONL):
    rows = load_corpus(corpus_path)
    texts = [r["text"] for r in rows]

    try:
        import lancedb
        from sentence_transformers import SentenceTransformer
        model = SentenceTransformer(EMBEDDING_MODEL_NAME)
        using_fallback = False
    except ImportError:
        # Fallback for environments without network access. See
        # common/embedding_lite.py and common/vector_store_lite.py
        # docstrings for exactly what this trades away.
        print("[build_vector_index] sentence-transformers/lancedb not installed -- "
              "using common/embedding_lite.py + vector_store_lite.py fallback. "
              "On your own machine: pip install sentence-transformers lancedb")
        from common import vector_store_lite as lancedb
        from common.embedding_lite import TfidfSvdEmbedder
        model = TfidfSvdEmbedder().fit(texts)
        using_fallback = True

    # normalize_embeddings=True -> cosine similarity via dot product, which
    # is what LanceDB's default metric expects and what makes RRF fusion's
    # rank-based logic robust to the scale mismatch with BM25 scores.
    embeddings = model.encode(
        texts, batch_size=64, show_progress_bar=True, normalize_embeddings=True
    )

    records = [
        {"doc_id": r["doc_id"], "text": r["text"], "vector": list(emb)}
        for r, emb in zip(rows, embeddings)
    ]

    db = lancedb.connect(str(VECTOR_DB_PATH))
    if VECTOR_TABLE_NAME in db.table_names():
        db.drop_table(VECTOR_TABLE_NAME)
    db.create_table(VECTOR_TABLE_NAME, data=records)

    if using_fallback:
        # The fitted TF-IDF+SVD transform IS the "model" here and must be
        # reused at query time (see embedding_lite.py) -- persist it next
        # to the vectors, the same way a real embedding model's weights
        # are loaded once and reused, never refit per query.
        with open(EMBEDDER_LITE_PATH, "wb") as f:
            pickle.dump(model, f)

    print(f"Built vector index over {len(records)} chunks -> {VECTOR_DB_PATH}"
          f"{' (fallback embedder)' if using_fallback else ''}")


if __name__ == "__main__":
    build_vector_index()
