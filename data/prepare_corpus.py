"""
Corpus preparation: produces data/storage/corpus.jsonl, one JSON object per
line: {"doc_id": str, "text": str, "source_id": str, "chunk_idx": int}

doc_id is the single join key used by BM25, the vector DB, and eval qrels.
Get this right once here and every other module just trusts it.

Two entry points:
  - load_msmarco(): real corpus, requires network + the `datasets` library.
    THIS IS THE PATH YOU RUN ON YOUR OWN MACHINE.
  - build_synthetic_corpus(): a small offline corpus used only to smoke-test
    the pipeline end-to-end without internet access. Not a substitute for
    real evaluation numbers -- see eval/evaluate.py docstring.
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config import CORPUS_JSONL, CHUNK_SIZE_TOKENS, CHUNK_OVERLAP_TOKENS


def chunk_text(text: str, chunk_size: int = CHUNK_SIZE_TOKENS,
                overlap: int = CHUNK_OVERLAP_TOKENS) -> list[str]:
    """Fixed-size, fixed-overlap whitespace-token chunking.

    Simple word-count chunking rather than a tokenizer-aware chunker --
    good enough for passage-length documents and keeps this module
    dependency-free. If you move to long documents, switch to a
    sentence-boundary-aware chunker so you don't split mid-sentence.
    """
    words = text.split()
    if len(words) <= chunk_size:
        return [text]
    chunks = []
    start = 0
    step = max(1, chunk_size - overlap)
    while start < len(words):
        chunk = words[start:start + chunk_size]
        chunks.append(" ".join(chunk))
        if start + chunk_size >= len(words):
            break
        start += step
    return chunks


def write_corpus(records: list[dict], path: Path = CORPUS_JSONL) -> int:
    """records: list of {"source_id": str, "text": str}. Chunks each,
    assigns doc_id = f"{source_id}_{chunk_idx}", writes JSONL. Returns
    number of chunks written."""
    n = 0
    with open(path, "w", encoding="utf-8") as f:
        for rec in records:
            chunks = chunk_text(rec["text"])
            for i, chunk in enumerate(chunks):
                row = {
                    "doc_id": f"{rec['source_id']}_{i}",
                    "text": chunk,
                    "source_id": rec["source_id"],
                    "chunk_idx": i,
                }
                f.write(json.dumps(row) + "\n")
                n += 1
    return n


def load_corpus(path: Path = CORPUS_JSONL) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def load_msmarco(limit: int = 200_000):
    """Real corpus path. Requires: pip install datasets, and network access
    to download from the Hugging Face Hub. Run this on your own machine,
    not in a network-isolated sandbox.
    """
    from datasets import load_dataset  # noqa: local import, optional dep

    ds = load_dataset("BeIR/msmarco", "corpus", split="corpus", streaming=True)
    records = []
    for i, row in enumerate(ds):
        if i >= limit:
            break
        records.append({"source_id": row["_id"], "text": row["text"]})
    n = write_corpus(records)
    print(f"Wrote {n} chunks from {len(records)} MS MARCO passages -> {CORPUS_JSONL}")


def build_synthetic_corpus(n_docs: int = 60):
    """Offline, dependency-free corpus for smoke-testing the pipeline logic
    (chunking / doc_id assignment / index build / retrieval / fusion /
    rerank / API contract) without network access. Small and templated on
    purpose -- do NOT use this to report NDCG numbers on your resume; it
    has no real relevance judgments beyond the synthetic ones generated in
    eval/build_synthetic_qrels.py.
    """
    topics = {
        "python": "Python is a high level interpreted programming language known for readable syntax and a large standard library. It supports object oriented, functional and procedural programming styles.",
        "search": "Information retrieval systems rank documents by relevance to a query. Classic approaches use inverted indexes and term frequency statistics such as BM25 to score matches.",
        "embeddings": "Dense vector embeddings map text into a continuous space where semantically similar passages sit close together, enabling nearest neighbor search beyond exact keyword overlap.",
        "docker": "Docker packages an application with its dependencies into a portable container image, ensuring the same environment runs consistently across development, staging and production.",
        "databases": "Relational databases organize data into tables with defined schemas and support transactions with ACID guarantees, while NoSQL systems trade some consistency for horizontal scalability.",
        "networking": "TCP provides reliable ordered delivery of a stream of bytes between two hosts, using acknowledgements and retransmission to recover from packet loss on unreliable networks.",
    }
    records = []
    i = 0
    keys = list(topics.keys())
    for d in range(n_docs):
        key = keys[d % len(keys)]
        base = topics[key]
        # vary the text slightly so chunks aren't byte-identical
        text = f"{base} (document variant {d}). " + base
        records.append({"source_id": f"doc{d}", "text": text, "topic": key})
        i += 1
    n = write_corpus([{"source_id": r["source_id"], "text": r["text"]} for r in records])
    # stash topic labels alongside for the synthetic qrels builder
    with open(Path(CORPUS_JSONL).with_name("corpus_topics.json"), "w") as f:
        json.dump({r["source_id"]: r["topic"] for r in records}, f)
    print(f"Wrote {n} synthetic chunks -> {CORPUS_JSONL}")
    return n


if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--source", choices=["msmarco", "synthetic"], default="synthetic")
    p.add_argument("--limit", type=int, default=200_000)
    args = p.parse_args()
    if args.source == "msmarco":
        load_msmarco(limit=args.limit)
    else:
        build_synthetic_corpus()
