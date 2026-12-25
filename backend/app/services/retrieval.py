import asyncio
from typing import Literal

from rank_bm25 import BM25Okapi
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.models import DocumentChunk
from app.schemas import RetrievedChunkSchema
from app.services.ingestion import tokenize_for_bm25


async def _vector_search(
    db: AsyncSession, query_embedding: list[float], limit: int
) -> list[tuple[DocumentChunk, float]]:
    distance_expr = DocumentChunk.embedding.cosine_distance(query_embedding)
    stmt = select(DocumentChunk, distance_expr.label("distance")).order_by(distance_expr).limit(limit)
    rows = (await db.execute(stmt)).all()
    return [(chunk, max(0.0, 1.0 - float(dist))) for chunk, dist in rows]


async def _bm25_search(
    db: AsyncSession, query: str, limit: int
) -> list[tuple[DocumentChunk, float]]:
    stmt = select(DocumentChunk)
    chunks = list((await db.execute(stmt)).scalars().all())
    if not chunks:
        return []

    corpus = [c.tokenized_content or tokenize_for_bm25(c.content) for c in chunks]
    bm25 = BM25Okapi(corpus)
    query_tokens = tokenize_for_bm25(query)
    scores = bm25.get_scores(query_tokens)

    scored = sorted(zip(chunks, scores), key=lambda x: float(x[1]), reverse=True)
    return [(c, float(s)) for c, s in scored[:limit] if s > 0.0]


async def hybrid_retrieve(
    db: AsyncSession,
    query: str,
    query_embedding: list[float],
    search_mode: Literal["hybrid", "vector", "bm25"] = "hybrid",
    top_k: int = 5,
    rrf_k: int = 60,
    alpha: float = 0.5,
) -> list[RetrievedChunkSchema]:
    candidate_limit = max(top_k * 3, 20)

    vector_results: list[tuple[DocumentChunk, float]] = []
    bm25_results: list[tuple[DocumentChunk, float]] = []

    if search_mode == "hybrid":
        vector_results, bm25_results = await asyncio.gather(
            _vector_search(db, query_embedding, candidate_limit),
            _bm25_search(db, query, candidate_limit),
        )
    elif search_mode == "vector":
        vector_results = await _vector_search(db, query_embedding, candidate_limit)
    elif search_mode == "bm25":
        bm25_results = await _bm25_search(db, query, candidate_limit)

    chunk_map: dict[int, dict] = {}

    for rank, (chunk, score) in enumerate(vector_results, start=1):
        chunk_map[chunk.id] = {
            "chunk": chunk,
            "vector_rank": rank,
            "vector_score": round(score, 4),
            "bm25_rank": None,
            "bm25_score": None,
        }

    for rank, (chunk, score) in enumerate(bm25_results, start=1):
        if chunk.id not in chunk_map:
            chunk_map[chunk.id] = {
                "chunk": chunk,
                "vector_rank": None,
                "vector_score": None,
                "bm25_rank": rank,
                "bm25_score": round(score, 4),
            }
        else:
            chunk_map[chunk.id]["bm25_rank"] = rank
            chunk_map[chunk.id]["bm25_score"] = round(score, 4)

    fused: list[RetrievedChunkSchema] = []
    for entry in chunk_map.values():
        c: DocumentChunk = entry["chunk"]
        v_rank = entry["vector_rank"]
        b_rank = entry["bm25_rank"]

        rrf_score = 0.0
        if search_mode == "hybrid":
            if v_rank is not None:
                rrf_score += alpha * (1.0 / (rrf_k + v_rank))
            if b_rank is not None:
                rrf_score += (1.0 - alpha) * (1.0 / (rrf_k + b_rank))
        elif search_mode == "vector" and v_rank is not None:
            rrf_score = 1.0 / (rrf_k + v_rank)
        elif search_mode == "bm25" and b_rank is not None:
            rrf_score = 1.0 / (rrf_k + b_rank)

        fused.append(
            RetrievedChunkSchema(
                chunk_id=c.id,
                doc_name=c.doc_name,
                page_num=c.page_num,
                section_header=c.section_header,
                content=c.content,
                bm25_rank=b_rank,
                bm25_score=entry["bm25_score"],
                vector_rank=v_rank,
                vector_score=entry["vector_score"],
                rrf_score=round(rrf_score, 6),
            )
        )

    fused.sort(key=lambda x: x.rrf_score, reverse=True)
    return fused[:top_k]
