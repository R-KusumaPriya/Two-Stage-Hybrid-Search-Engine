from pydantic import BaseModel, Field


class ResultItem(BaseModel):
    doc_id: str
    score: float
    text: str
    bm25_rank: int | None = None
    vector_rank: int | None = None


class SearchResponse(BaseModel):
    query: str
    reranked: bool
    k: int
    results: list[ResultItem]
    latency_ms: dict[str, float]


class HealthResponse(BaseModel):
    status: str
    bm25_index_loaded: bool
    vector_index_loaded: bool
