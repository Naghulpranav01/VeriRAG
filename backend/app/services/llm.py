import asyncio
from groq import AsyncGroq

from app.config import settings
from app.schemas import RetrievedChunkSchema


def _build_prompt(query: str, chunks: list[RetrievedChunkSchema]) -> str:
    context_blocks = []
    for idx, c in enumerate(chunks, start=1):
        header = f"[{idx}] ({c.doc_name}, p.{c.page_num})"
        if c.section_header:
            header += f" - {c.section_header}"
        context_blocks.append(f"{header}\n{c.content}")

    context_str = "\n\n---\n\n".join(context_blocks)
    return (
        "You are a precise technical assistant. Answer the user's question using ONLY the provided "
        "context chunks. Cite sources inline using [1], [2], etc. If the context does not contain "
        "the answer, state that clearly.\n\n"
        f"Context:\n{context_str}\n\n"
        f"Question: {query}\n\nAnswer:"
    )


def _degraded_fallback(chunks: list[RetrievedChunkSchema], reason: str) -> str:
    if not chunks:
        return f"[DEGRADED MODE: {reason}] No relevant context chunks were found."
    snippets = "\n".join(
        f"[{i}] ({c.doc_name}): {c.content[:220].strip()}..."
        for i, c in enumerate(chunks[:3], start=1)
    )
    return f"[DEGRADED MODE: {reason}] Returning top retrieved context:\n\n{snippets}"


async def generate_answer_with_budget(
    query: str,
    chunks: list[RetrievedChunkSchema],
    remaining_budget_ms: float,
) -> tuple[str, bool]:
    """Generate answer via Groq within remaining_budget_ms. Returns (answer, degraded)."""
    if not chunks:
        return "No documents are indexed yet. Please ingest documents or click 'Seed Sample Docs'.", False

    if remaining_budget_ms <= 50:
        return _degraded_fallback(chunks, "Latency budget exhausted before LLM call"), True

    if not settings.groq_api_key or settings.groq_api_key == "your_groq_api_key_here":
        return _degraded_fallback(chunks, "GROQ_API_KEY not configured"), True

    client = AsyncGroq(api_key=settings.groq_api_key)
    prompt = _build_prompt(query, chunks)
    timeout_sec = max(0.2, remaining_budget_ms / 1000.0)

    try:
        resp = await asyncio.wait_for(
            client.chat.completions.create(
                model=settings.groq_model,
                messages=[{"role": "user", "content": prompt}],
                temperature=0.1,
                max_tokens=512,
            ),
            timeout=timeout_sec,
        )
        content = resp.choices[0].message.content or ""
        return content.strip(), False
    except asyncio.TimeoutError:
        return _degraded_fallback(chunks, f"Groq timed out after {int(remaining_budget_ms)}ms budget"), True
    except Exception as exc:
        return _degraded_fallback(chunks, f"Groq error: {type(exc).__name__}"), True
