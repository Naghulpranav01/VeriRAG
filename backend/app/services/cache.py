import datetime
from typing import Any, Optional

from sqlalchemy import delete, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.models import SemanticCache


async def check_semantic_cache(
    db: AsyncSession,
    query_embedding: list[float],
    threshold: float = 0.92,
) -> tuple[Optional[SemanticCache], Optional[float]]:
    distance_expr = SemanticCache.query_embedding.cosine_distance(query_embedding)
    stmt = select(SemanticCache, distance_expr.label("distance")).order_by(distance_expr).limit(1)
    row = (await db.execute(stmt)).first()
    if not row:
        return None, None

    entry, dist = row
    similarity = max(0.0, 1.0 - float(dist))
    if similarity >= threshold:
        entry.hit_count += 1
        entry.last_hit_at = datetime.datetime.now(datetime.timezone.utc)
        await db.commit()
        return entry, round(similarity, 4)

    return None, round(similarity, 4)


async def store_semantic_cache(
    db: AsyncSession,
    query_text: str,
    query_embedding: list[float],
    answer: str,
    retrieved_chunks: list[dict[str, Any]],
) -> SemanticCache:
    entry = SemanticCache(
        query_text=query_text,
        query_embedding=query_embedding,
        answer=answer,
        retrieved_chunks=retrieved_chunks,
        hit_count=0,
    )
    db.add(entry)
    await db.commit()
    await db.refresh(entry)
    return entry


async def clear_semantic_cache(db: AsyncSession) -> int:
    res = await db.execute(delete(SemanticCache))
    await db.commit()
    return res.rowcount or 0
