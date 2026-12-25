import json
import os
import time
from typing import Any

import numpy as np
from fastapi import APIRouter, Depends, File, HTTPException, Query, UploadFile
from sqlalchemy import desc, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.config import settings
from app.database import get_db
from app.models import Document, QueryTrace, SemanticCache
from app.schemas import (
    BatchEvalModeSummary,
    BatchEvalRequest,
    BatchEvalResponse,
    CacheEntrySchema,
    DocumentSchema,
    EvalResultSchema,
    EvalSingleRequest,
    QueryRequest,
    QueryResponse,
    RetrievedChunkSchema,
    TraceSchema,
)
from app.services.cache import check_semantic_cache, clear_semantic_cache, store_semantic_cache
from app.services.embeddings import embed_text
from app.services.evals import evaluate_rag_response
from app.services.ingestion import ingest_document, seed_sample_documents
from app.services.llm import generate_answer_with_budget
from app.services.metrics import (
    rag_cache_hits_total,
    rag_faithfulness_score,
    rag_latency_ms,
    rag_requests_total,
)
from app.services.retrieval import hybrid_retrieve

router = APIRouter(prefix="/api")


@router.post("/ingest", response_model=DocumentSchema)
async def ingest_file(
    file: UploadFile = File(...),
    chunk_size: int = Query(default=settings.default_chunk_size, ge=100, le=4000),
    chunk_overlap: int = Query(default=settings.default_chunk_overlap, ge=0, le=1000),
    db: AsyncSession = Depends(get_db),
):
    content = await file.read()
    if not content:
        raise HTTPException(status_code=400, detail="Uploaded file is empty")
    doc = await ingest_document(
        db=db,
        filename=file.filename or "uploaded.txt",
        content_bytes=content,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )
    return doc


@router.post("/seed", response_model=list[DocumentSchema])
async def seed_docs(db: AsyncSession = Depends(get_db)):
    docs = await seed_sample_documents(db)
    return docs


@router.get("/documents", response_model=list[DocumentSchema])
async def list_documents(db: AsyncSession = Depends(get_db)):
    rows = (await db.execute(select(Document).order_by(desc(Document.created_at)))).scalars().all()
    return list(rows)


async def _execute_query(db: AsyncSession, req: QueryRequest) -> QueryResponse:
    t_start = time.perf_counter()

    # 1. Embed query
    t0 = time.perf_counter()
    query_embedding = embed_text(req.query)
    embed_ms = round((time.perf_counter() - t0) * 1000, 2)

    # 2. Semantic Cache Check
    cache_check_ms = 0.0
    cache_hit = False
    cache_similarity = None
    matched_cache_query = None

    if req.use_cache:
        t1 = time.perf_counter()
        cached_entry, sim = await check_semantic_cache(
            db, query_embedding, threshold=req.cache_threshold
        )
        cache_check_ms = round((time.perf_counter() - t1) * 1000, 2)
        cache_similarity = sim
        if cached_entry is not None:
            cache_hit = True
            matched_cache_query = cached_entry.query_text
            total_ms = round((time.perf_counter() - t_start) * 1000, 2)
            chunks = [RetrievedChunkSchema(**c) for c in (cached_entry.retrieved_chunks or [])]

            trace = QueryTrace(
                query_text=req.query,
                answer=cached_entry.answer,
                search_mode=req.search_mode,
                cache_hit=True,
                cache_similarity=cache_similarity,
                matched_cache_query=matched_cache_query,
                budget_ms=req.latency_budget_ms,
                budget_exceeded=total_ms > req.latency_budget_ms,
                degraded=False,
                embed_ms=embed_ms,
                cache_check_ms=cache_check_ms,
                retrieval_ms=0.0,
                llm_ttft_ms=0.0,
                total_ms=total_ms,
                retrieved_chunks=[c.model_dump() for c in chunks],
            )
            db.add(trace)
            await db.commit()
            await db.refresh(trace)

            rag_requests_total.labels(req.search_mode, "true", "false").inc()
            rag_cache_hits_total.inc()
            rag_latency_ms.observe(total_ms)

            return QueryResponse(
                trace_id=trace.id,
                query=req.query,
                answer=cached_entry.answer,
                search_mode=req.search_mode,
                cache_hit=True,
                cache_similarity=cache_similarity,
                matched_cache_query=matched_cache_query,
                budget_ms=req.latency_budget_ms,
                budget_exceeded=trace.budget_exceeded,
                degraded=False,
                embed_ms=embed_ms,
                cache_check_ms=cache_check_ms,
                retrieval_ms=0.0,
                llm_ttft_ms=0.0,
                total_ms=total_ms,
                chunks=chunks,
            )

    # 3. Hybrid Retrieval
    t2 = time.perf_counter()
    chunks = await hybrid_retrieve(
        db=db,
        query=req.query,
        query_embedding=query_embedding,
        search_mode=req.search_mode,
        top_k=req.top_k,
        rrf_k=req.rrf_k,
        alpha=req.alpha,
    )
    retrieval_ms = round((time.perf_counter() - t2) * 1000, 2)

    # 4. Groq LLM Generation with Latency Budget
    elapsed_ms = (time.perf_counter() - t_start) * 1000
    remaining_ms = req.latency_budget_ms - elapsed_ms

    t3 = time.perf_counter()
    answer, degraded = await generate_answer_with_budget(req.query, chunks, remaining_ms)
    llm_ttft_ms = round((time.perf_counter() - t3) * 1000, 2)

    total_ms = round((time.perf_counter() - t_start) * 1000, 2)
    budget_exceeded = total_ms > req.latency_budget_ms or degraded

    if req.use_cache and not degraded and chunks:
        await store_semantic_cache(
            db=db,
            query_text=req.query,
            query_embedding=query_embedding,
            answer=answer,
            retrieved_chunks=[c.model_dump() for c in chunks],
        )

    trace = QueryTrace(
        query_text=req.query,
        answer=answer,
        search_mode=req.search_mode,
        cache_hit=False,
        cache_similarity=cache_similarity,
        matched_cache_query=None,
        budget_ms=req.latency_budget_ms,
        budget_exceeded=budget_exceeded,
        degraded=degraded,
        embed_ms=embed_ms,
        cache_check_ms=cache_check_ms,
        retrieval_ms=retrieval_ms,
        llm_ttft_ms=llm_ttft_ms,
        total_ms=total_ms,
        retrieved_chunks=[c.model_dump() for c in chunks],
    )
    db.add(trace)
    await db.commit()
    await db.refresh(trace)

    rag_requests_total.labels(req.search_mode, "false", str(degraded).lower()).inc()
    rag_latency_ms.observe(total_ms)

    return QueryResponse(
        trace_id=trace.id,
        query=req.query,
        answer=answer,
        search_mode=req.search_mode,
        cache_hit=False,
        cache_similarity=cache_similarity,
        matched_cache_query=None,
        budget_ms=req.latency_budget_ms,
        budget_exceeded=budget_exceeded,
        degraded=degraded,
        embed_ms=embed_ms,
        cache_check_ms=cache_check_ms,
        retrieval_ms=retrieval_ms,
        llm_ttft_ms=llm_ttft_ms,
        total_ms=total_ms,
        chunks=chunks,
    )


@router.post("/query", response_model=QueryResponse)
async def query_rag(req: QueryRequest, db: AsyncSession = Depends(get_db)):
    return await _execute_query(db, req)


@router.post("/eval/single", response_model=EvalResultSchema)
async def eval_single(req: EvalSingleRequest, db: AsyncSession = Depends(get_db)):
    trace: QueryTrace | None = None
    if req.trace_id is not None:
        trace = await db.get(QueryTrace, req.trace_id)
        if not trace:
            raise HTTPException(status_code=404, detail="Trace not found")
        query = trace.query_text
        answer = trace.answer
        contexts = [c.get("content", "") for c in (trace.retrieved_chunks or [])]
    else:
        if not req.query or not req.answer:
            raise HTTPException(status_code=400, detail="Provide trace_id or query+answer")
        query = req.query
        answer = req.answer
        contexts = req.contexts or []

    result = await evaluate_rag_response(query, answer, contexts, trace_id=req.trace_id)
    if trace is not None:
        trace.faithfulness_score = result.faithfulness_score
        trace.answer_relevance_score = result.answer_relevance_score
        trace.context_precision_score = result.context_precision_score
        trace.flagged_claims = result.flagged_claims
        trace.eval_reasoning = result.reasoning
        await db.commit()

    rag_faithfulness_score.set(result.faithfulness_score)
    return result


@router.post("/eval/batch", response_model=BatchEvalResponse)
async def eval_batch(req: BatchEvalRequest, db: AsyncSession = Depends(get_db)):
    golden_path = os.path.join(os.getcwd(), "evals", "golden_set.json")
    if not os.path.exists(golden_path):
        golden_path = "/app/evals/golden_set.json"
    if not os.path.exists(golden_path):
        raise HTTPException(status_code=404, detail="evals/golden_set.json not found")

    with open(golden_path, "r", encoding="utf-8") as f:
        golden_items: list[dict[str, Any]] = json.load(f)

    summaries: list[BatchEvalModeSummary] = []

    for mode in req.search_modes:
        faith_scores, rel_scores, prec_scores, latencies = [], [], [], []
        hits = 0
        flagged_examples: list[dict[str, Any]] = []

        for item in golden_items:
            q_req = QueryRequest(
                query=item["question"],
                search_mode=mode,
                use_cache=req.use_cache,
                top_k=req.top_k,
                latency_budget_ms=5000,
            )
            q_res = await _execute_query(db, q_req)
            latencies.append(q_res.total_ms)
            if q_res.cache_hit:
                hits += 1

            ev = await evaluate_rag_response(
                query=item["question"],
                answer=q_res.answer,
                contexts=[c.content for c in q_res.chunks],
                trace_id=q_res.trace_id,
            )
            faith_scores.append(ev.faithfulness_score)
            rel_scores.append(ev.answer_relevance_score)
            prec_scores.append(ev.context_precision_score)

            if ev.flagged_claims:
                flagged_examples.append(
                    {
                        "question": item["question"],
                        "answer": q_res.answer,
                        "flagged_claims": ev.flagged_claims,
                        "reasoning": ev.reasoning,
                    }
                )

        summaries.append(
            BatchEvalModeSummary(
                search_mode=mode,
                avg_faithfulness=round(float(np.mean(faith_scores)), 3) if faith_scores else 0.0,
                avg_answer_relevance=round(float(np.mean(rel_scores)), 3) if rel_scores else 0.0,
                avg_context_precision=round(float(np.mean(prec_scores)), 3) if prec_scores else 0.0,
                avg_latency_ms=round(float(np.mean(latencies)), 2) if latencies else 0.0,
                p50_latency_ms=round(float(np.percentile(latencies, 50)), 2) if latencies else 0.0,
                p95_latency_ms=round(float(np.percentile(latencies, 95)), 2) if latencies else 0.0,
                cache_hit_rate=round(hits / len(golden_items), 3) if golden_items else 0.0,
                total_questions=len(golden_items),
                flagged_examples=flagged_examples[:5],
            )
        )

    return BatchEvalResponse(summaries=summaries)


@router.get("/traces", response_model=list[TraceSchema])
async def list_traces(
    limit: int = Query(default=50, ge=1, le=200),
    offset: int = Query(default=0, ge=0),
    db: AsyncSession = Depends(get_db),
):
    stmt = select(QueryTrace).order_by(desc(QueryTrace.created_at)).offset(offset).limit(limit)
    rows = (await db.execute(stmt)).scalars().all()
    return list(rows)


@router.get("/cache", response_model=list[CacheEntrySchema])
async def list_cache(db: AsyncSession = Depends(get_db)):
    stmt = select(SemanticCache).order_by(desc(SemanticCache.hit_count), desc(SemanticCache.created_at))
    rows = (await db.execute(stmt)).scalars().all()
    return list(rows)


@router.delete("/cache")
async def delete_cache(db: AsyncSession = Depends(get_db)):
    deleted = await clear_semantic_cache(db)
    return {"deleted": deleted}
