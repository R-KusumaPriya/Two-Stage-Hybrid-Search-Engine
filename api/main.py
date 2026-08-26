"""
FastAPI service for the hybrid search engine.

Deliberately thin: this file's only job is HTTP concerns (route
definitions, query param validation, status codes, startup/shutdown
lifecycle). All actual search logic lives in api/search_service.run_search,
which is plain Python with no FastAPI/Pydantic dependency and is unit
tested directly in tests/test_search_service.py -- if you're auditing this
project's correctness, that test file (not this one) is where the real
verification happened, because api/main.py itself requires a running
FastAPI/uvicorn process to exercise, e.g. via `pytest` + `httpx.TestClient`
or a manual `curl` once the server is up.

Design note: index building is an offline step (indexing/build_bm25.py,
indexing/build_vector_index.py run via CLI / Docker entrypoint before the
API starts) -- the API only ever LOADS pre-built indexes at startup.
Building an index inside a request handler, or on every container boot,
would make latency unpredictable and couple "is the API healthy" to
"did the multi-minute embedding job finish."
"""
from site import venv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from fastapi import FastAPI, HTTPException, Query
from contextlib import asynccontextmanager

from config import DEFAULT_RESULT_K, RETRIEVER_TOP_K, RERANK_CANDIDATE_COUNT
from api.schemas import SearchResponse, ResultItem, HealthResponse
from api.search_service import run_search
from retrieval.bm25_retriever import BM25Retriever
from retrieval.vector_retriever import VectorRetriever
from rerank.cross_encoder import CrossEncoderReranker

STATE = {"bm25": None, "vector": None, "reranker": None}


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Loaded once at startup, reused across requests -- loading a
    # sentence-transformer or unpickling BM25 per-request would dominate
    # latency far more than the actual search work.
    try:
        STATE["bm25"] = BM25Retriever()
    except FileNotFoundError:
        print("[startup] WARNING: BM25 index not found. Run indexing/build_bm25.py first.")
    try:
        STATE["vector"] = VectorRetriever()
    except Exception as e:
        print(f"[startup] WARNING: vector index not available ({e}). "
              f"Run indexing/build_vector_index.py first.")
    try:
        STATE["reranker"] = CrossEncoderReranker()
    except Exception as e:
        print(f"[startup] WARNING: cross-encoder not available ({e}).")
    yield
    STATE.clear()


app = FastAPI(title="Hybrid Search Engine", lifespan=lifespan)


@app.get("/health", response_model=HealthResponse)
def health():
    return HealthResponse(
        status="ok",
        bm25_index_loaded=STATE["bm25"] is not None,
        vector_index_loaded=STATE["vector"] is not None,
    )


@app.get("/search", response_model=SearchResponse)
def search(
    q: str = Query(..., min_length=1, description="search query"),
    k: int = Query(DEFAULT_RESULT_K, ge=1, le=100),
    rerank: bool = Query(True, description="apply cross-encoder reranking stage"),
):
    retrievers = [r for r in (STATE["bm25"], STATE["vector"]) if r is not None]

    try:
        outcome = run_search(
            retrievers=retrievers,
            reranker=STATE["reranker"],
            query=q, k=k, rerank=rerank,
            retriever_top_k=RETRIEVER_TOP_K,
            rerank_candidate_count=RERANK_CANDIDATE_COUNT,
        )
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except RuntimeError as e:
        raise HTTPException(status_code=503, detail=str(e))

    return SearchResponse(
        query=outcome.query, reranked=outcome.reranked, k=outcome.k,
        results=[ResultItem(**vars(r)) for r in outcome.results],
        latency_ms=outcome.latency_ms,
    )
