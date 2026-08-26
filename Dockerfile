# --- Build stage: install deps + build indexes offline -----------------
FROM python:3.11-slim AS builder

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir --break-system-packages -r requirements.txt

COPY . .

# Index building is an OFFLINE step, done here at image-build time, never
# inside the running API container -- this keeps container startup fast
# and predictable, and keeps "is the API healthy" decoupled from "did a
# multi-minute embedding job finish" (see api/main.py's docstring).
#
# This bakes the SYNTHETIC demo corpus into the image so `docker run` works
# out of the box. For a real corpus: run
#   docker run -v $(pwd)/data:/app/data <image> python3 data/prepare_corpus.py --source msmarco
# once, on a machine with internet, then rebuild (or bind-mount /app/data
# at runtime so the container uses your real indexes instead of the demo).
RUN python3 data/prepare_corpus.py --source synthetic \
    && python3 indexing/build_bm25.py \
    && python3 indexing/build_vector_index.py \
    && python3 eval/build_synthetic_qrels.py

# --- Runtime stage: slim image, no build tools -------------------------
FROM python:3.11-slim

WORKDIR /app

COPY --from=builder /usr/local/lib/python3.11/site-packages /usr/local/lib/python3.11/site-packages
COPY --from=builder /app /app

EXPOSE 8000

# --workers 1 for the demo; a real deployment behind a load balancer would
# run multiple workers, each loading its own copy of the indexes into
# memory -- worth sizing against available RAM before scaling workers up,
# since BM25 + vector index + cross-encoder weights are all loaded per
# worker process.
CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000"]
