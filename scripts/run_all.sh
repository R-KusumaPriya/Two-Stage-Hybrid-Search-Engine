#!/usr/bin/env bash
# Runs the full pipeline from scratch: data -> both indexes -> qrels -> eval.
# Use --source msmarco (requires `pip install datasets` + internet) for the
# real corpus; defaults to the offline synthetic demo corpus.
set -euo pipefail

SOURCE="${1:-synthetic}"

echo "=== Step 1: corpus prep (source=$SOURCE) ==="
python3 data/prepare_corpus.py --source "$SOURCE"

echo "=== Step 2: BM25 index ==="
python3 indexing/build_bm25.py

echo "=== Step 3: vector index ==="
python3 indexing/build_vector_index.py

echo "=== Step 6: qrels + evaluation ==="
if [ "$SOURCE" = "synthetic" ]; then
  python3 eval/build_synthetic_qrels.py
fi
python3 eval/evaluate.py

echo "=== Running test suite ==="
for f in tests/test_*.py; do
  echo "--- $f ---"
  python3 "$f"
done

echo ""
echo "All steps complete. Start the API with:"
echo "  uvicorn api.main:app --reload"
