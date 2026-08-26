"""
Builds a tiny synthetic query set + qrels for the synthetic corpus, so the
evaluation harness (eval/evaluate.py) has something to compute NDCG@10
against offline, without MS MARCO / network access.

Real usage: MS MARCO ships official qrels (query_id -> {doc_id: relevance}).
Point eval/evaluate.py at those instead -- see its docstring. This file is
a stand-in ONLY for exercising the eval code path offline.

Relevance model here: for each topic, one query is written by hand; every
corpus chunk whose source doc was generated under that topic is relevance
1, everything else is 0. This is obviously weaker than human relevance
judgments but is enough to sanity-check that BM25/vector/RRF/rerank are
correctly plumbed and that NDCG actually differentiates them.
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config import DATA_DIR, CORPUS_JSONL

QUERIES = {
    "q_python": "What is the Python programming language known for?",
    "q_search": "How do information retrieval systems rank documents?",
    "q_embeddings": "What are dense vector embeddings used for?",
    "q_docker": "What problem does Docker solve for deploying applications?",
    "q_databases": "What guarantees do relational databases provide?",
    "q_networking": "How does TCP ensure reliable delivery of data?",
}
TOPIC_OF_QUERY = {
    "q_python": "python", "q_search": "search", "q_embeddings": "embeddings",
    "q_docker": "docker", "q_databases": "databases", "q_networking": "networking",
}

QUERIES_PATH = DATA_DIR / "queries.jsonl"
QRELS_PATH = DATA_DIR / "qrels.json"


def build():
    topics_path = Path(CORPUS_JSONL).with_name("corpus_topics.json")
    if not topics_path.exists():
        raise FileNotFoundError(
            "corpus_topics.json not found -- run data/prepare_corpus.py "
            "--source synthetic first."
        )
    source_topic = json.loads(topics_path.read_text())  # source_id -> topic
    corpus_rows = [json.loads(l) for l in open(CORPUS_JSONL)]

    with open(QUERIES_PATH, "w") as f:
        for qid, text in QUERIES.items():
            f.write(json.dumps({"query_id": qid, "text": text}) + "\n")

    qrels = {}
    for qid, topic in TOPIC_OF_QUERY.items():
        qrels[qid] = {
            row["doc_id"]: 1
            for row in corpus_rows
            if source_topic.get(row["source_id"]) == topic
        }
    QRELS_PATH.write_text(json.dumps(qrels, indent=2))
    print(f"Wrote {len(QUERIES)} queries -> {QUERIES_PATH}")
    print(f"Wrote qrels -> {QRELS_PATH}")


if __name__ == "__main__":
    build()
