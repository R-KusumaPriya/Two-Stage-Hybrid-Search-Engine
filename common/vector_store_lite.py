"""
A dependency-free stand-in for LanceDB, used ONLY when lancedb isn't
installed (no network to pip install it). Brute-force cosine search over
a numpy array -- perfectly fine at the corpus sizes this project's offline
demo uses (tens of thousands of vectors, not the billions a real ANN index
like LanceDB/Qdrant/HNSW is built for). At real scale, brute force becomes
the bottleneck long before BM25 does -- that's precisely the tradeoff a
real vector DB with an ANN index (IVF, HNSW) exists to solve, and it's
worth saying explicitly rather than pretending this scales.

Interface deliberately mirrors the subset of LanceDB's API this project
uses (`connect`, `create_table`, `open_table`, `.search(vec).limit(k).to_list()`)
so retrieval/vector_retriever.py and indexing/build_vector_index.py don't
need separate code paths for the fallback vs. the real library -- only the
import at the top changes.

On your own machine:
    pip install lancedb
"""
import pickle
from pathlib import Path

import numpy as np


class _LiteTable:
    def __init__(self, records: list[dict]):
        self.records = records
        self.doc_ids = [r["doc_id"] for r in records]
        self.texts = [r["text"] for r in records]
        self.vectors = np.array([r["vector"] for r in records], dtype=np.float32)

    def search(self, query_vector):
        return _LiteQuery(self, np.asarray(query_vector, dtype=np.float32))


class _LiteQuery:
    def __init__(self, table: "_LiteTable", query_vector: np.ndarray):
        self.table = table
        self.query_vector = query_vector
        self._limit = 10

    def limit(self, k: int):
        self._limit = k
        return self

    def to_list(self) -> list[dict]:
        if len(self.table.vectors) == 0:
            return []
        # vectors are assumed pre-normalized (unit length) by the embedder,
        # same assumption LanceDB's cosine metric makes -- so dot product
        # IS cosine similarity here, no extra normalization needed.
        sims = self.table.vectors @ self.query_vector
        distances = 1.0 - sims  # mirror LanceDB's cosine "_distance" convention (lower = better)
        top_idx = np.argsort(distances)[: self._limit]
        return [
            {
                "doc_id": self.table.doc_ids[i],
                "text": self.table.texts[i],
                "_distance": float(distances[i]),
            }
            for i in top_idx
        ]


class LiteVectorDB:
    def __init__(self, path: Path):
        self.path = Path(path)
        self.path.mkdir(parents=True, exist_ok=True)
        self._tables: dict[str, _LiteTable] = {}

    def table_names(self) -> list[str]:
        return [p.stem for p in self.path.glob("*.pkl")]

    def create_table(self, name: str, data: list[dict]):
        table = _LiteTable(data)
        self._tables[name] = table
        with open(self._table_path(name), "wb") as f:
            pickle.dump(data, f)
        return table

    def open_table(self, name: str) -> _LiteTable:
        if name in self._tables:
            return self._tables[name]
        table_path = self._table_path(name)
        if not table_path.exists():
            raise FileNotFoundError(f"table '{name}' not found at {table_path}")
        with open(table_path, "rb") as f:
            data = pickle.load(f)
        table = _LiteTable(data)
        self._tables[name] = table
        return table

    def drop_table(self, name: str):
        self._tables.pop(name, None)
        self._table_path(name).unlink(missing_ok=True)

    def _table_path(self, name: str) -> Path:
        return self.path / f"{name}.pkl"


def connect(path: str) -> LiteVectorDB:
    return LiteVectorDB(Path(path))
