from datetime import datetime
from typing import Any, Literal, Optional
from pydantic import BaseModel, Field


class RetrievedChunkSchema(BaseModel):
    chunk_id: int
    doc_name: str
    page_num: int
    section_header: Optional[str] = None
    content: str
    bm25_rank: Optional[int] = None
    bm25_score: Optional[float] = None
    vector_rank: Optional[int] = None
    vector_score: Optional[float] = None
    rrf_score: float


class QueryRequest(BaseModel):
    query: str = Field(..., min_length=1)
    search_mode: Literal["hybrid", "vector", "bm25"] = "hybrid"
    use_cache: bool = True
    cache_threshold: float = Field(default=0.92, ge=0.5, le=1.0)
    top_k: int = Field(default=5, ge=1, le=20)
    rrf_k: int = Field(default=60, ge=1, le=200)
    alpha: float = Field(default=0.5, ge=0.0, le=1.0, description="Weight for vector vs BM25 in RRF")
    latency_budget_ms: int = Field(default=1500, ge=100, le=30000)


class QueryResponse(BaseModel):
    trace_id: int
    query: str
    answer: str
    search_mode: str
    cache_hit: bool
    cache_similarity: Optional[float] = None
    matched_cache_query: Optional[str] = None
    budget_ms: int
    budget_exceeded: bool
    degraded: bool
    embed_ms: float
    cache_check_ms: float
    retrieval_ms: float
    llm_ttft_ms: float
    total_ms: float
    chunks: list[RetrievedChunkSchema]


class EvalSingleRequest(BaseModel):
    trace_id: Optional[int] = None
    query: Optional[str] = None
    answer: Optional[str] = None
    contexts: Optional[list[str]] = None


class EvalResultSchema(BaseModel):
    trace_id: Optional[int] = None
    faithfulness_score: float
    answer_relevance_score: float
    context_precision_score: float
    flagged_claims: list[str]
    reasoning: str


class BatchEvalRequest(BaseModel):
    search_modes: list[Literal["hybrid", "vector", "bm25"]] = ["hybrid", "vector", "bm25"]
    use_cache: bool = False
    top_k: int = 5


class BatchEvalModeSummary(BaseModel):
    search_mode: str
    avg_faithfulness: float
    avg_answer_relevance: float
    avg_context_precision: float
    avg_latency_ms: float
    p50_latency_ms: float
    p95_latency_ms: float
    cache_hit_rate: float
    total_questions: int
    flagged_examples: list[dict[str, Any]]


class BatchEvalResponse(BaseModel):
    summaries: list[BatchEvalModeSummary]


class DocumentSchema(BaseModel):
    id: int
    filename: str
    file_type: str
    chunk_count: int
    created_at: datetime

    class Config:
        from_attributes = True


class CacheEntrySchema(BaseModel):
    id: int
    query_text: str
    answer: str
    hit_count: int
    created_at: datetime
    last_hit_at: Optional[datetime] = None

    class Config:
        from_attributes = True


class TraceSchema(BaseModel):
    id: int
    query_text: str
    answer: str
    search_mode: str
    cache_hit: bool
    cache_similarity: Optional[float]
    matched_cache_query: Optional[str]
    budget_ms: int
    budget_exceeded: bool
    degraded: bool
    embed_ms: float
    cache_check_ms: float
    retrieval_ms: float
    llm_ttft_ms: float
    total_ms: float
    faithfulness_score: Optional[float]
    answer_relevance_score: Optional[float]
    context_precision_score: Optional[float]
    eval_reasoning: Optional[str]
    flagged_claims: list[str]
    created_at: datetime

    class Config:
        from_attributes = True
