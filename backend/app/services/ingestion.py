import io
import re
from typing import Optional

from pypdf import PdfReader
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.config import settings
from app.models import Document, DocumentChunk
from app.services.embeddings import embed_batch

SEPARATORS = ["\n\n", "\n", ". ", " ", ""]


def tokenize_for_bm25(text: str) -> list[str]:
    return re.findall(r"\w+", text.lower())


def recursive_character_split(
    text: str,
    chunk_size: int = 512,
    chunk_overlap: int = 64,
    separators: list[str] | None = None,
) -> list[str]:
    """Split text recursively using a hierarchy of separators while respecting chunk_size and chunk_overlap."""
    if separators is None:
        separators = SEPARATORS

    text = text.strip()
    if not text:
        return []
    if len(text) <= chunk_size:
        return [text]

    sep = ""
    for candidate in separators:
        if candidate == "" or candidate in text:
            sep = candidate
            break

    if sep:
        splits = text.split(sep)
    else:
        splits = list(text)

    chunks: list[str] = []
    current = ""

    for part in splits:
        piece = part if not sep else (part + sep if sep != "\n\n" else part)
        if len(current) + len(piece) <= chunk_size:
            current += piece
        else:
            if current.strip():
                chunks.append(current.strip())
            if len(piece) > chunk_size and len(separators) > 1:
                sub_chunks = recursive_character_split(
                    piece, chunk_size, chunk_overlap, separators[1:]
                )
                chunks.extend(sub_chunks)
                current = ""
            else:
                # Apply overlap from the end of the previous chunk
                if chunk_overlap > 0 and chunks:
                    tail = chunks[-1][-chunk_overlap:]
                    current = tail + piece
                else:
                    current = piece

    if current.strip():
        chunks.append(current.strip())

    return chunks


def extract_section_header(text: str) -> Optional[str]:
    for line in text.splitlines():
        stripped = line.strip()
        if stripped.startswith("#"):
            return stripped.lstrip("#").strip()[:250]
    return None


def parse_file_pages(filename: str, content_bytes: bytes) -> list[tuple[int, str]]:
    """Return list of (page_num, text) tuples."""
    lower = filename.lower()
    if lower.endswith(".pdf"):
        reader = PdfReader(io.BytesIO(content_bytes))
        pages = []
        for idx, page in enumerate(reader.pages, start=1):
            txt = page.extract_text() or ""
            if txt.strip():
                pages.append((idx, txt))
        return pages
    else:
        text = content_bytes.decode("utf-8", errors="replace")
        return [(1, text)]


async def ingest_document(
    db: AsyncSession,
    filename: str,
    content_bytes: bytes,
    chunk_size: int = settings.default_chunk_size,
    chunk_overlap: int = settings.default_chunk_overlap,
) -> Document:
    file_type = filename.rsplit(".", 1)[-1].lower() if "." in filename else "txt"
    pages = parse_file_pages(filename, content_bytes)

    raw_chunks: list[dict] = []
    chunk_idx = 0
    current_header: Optional[str] = None

    for page_num, page_text in pages:
        splits = recursive_character_split(page_text, chunk_size=chunk_size, chunk_overlap=chunk_overlap)
        for s in splits:
            hdr = extract_section_header(s)
            if hdr:
                current_header = hdr
            raw_chunks.append(
                {
                    "page_num": page_num,
                    "chunk_index": chunk_idx,
                    "section_header": current_header,
                    "content": s,
                    "tokenized_content": tokenize_for_bm25(s),
                }
            )
            chunk_idx += 1

    embeddings = embed_batch([c["content"] for c in raw_chunks])

    doc = Document(filename=filename, file_type=file_type, chunk_count=len(raw_chunks))
    db.add(doc)
    await db.flush()

    for c, emb in zip(raw_chunks, embeddings):
        db.add(
            DocumentChunk(
                document_id=doc.id,
                doc_name=filename,
                page_num=c["page_num"],
                chunk_index=c["chunk_index"],
                section_header=c["section_header"],
                content=c["content"],
                tokenized_content=c["tokenized_content"],
                embedding=emb,
            )
        )

    await db.commit()
    await db.refresh(doc)
    return doc


SEED_DOCUMENTS: list[tuple[str, str]] = [
    (
        "rag_hybrid_search.md",
        """# Hybrid Search & Reciprocal Rank Fusion (RRF)

## Why Hybrid Search?
Dense vector search using sentence-transformers such as `all-MiniLM-L6-v2` excels at capturing semantic similarity and paraphrases, even when exact keywords do not match. However, dense embeddings can struggle with rare domain acronyms, exact error codes, product SKUs, or proper nouns.

Sparse keyword search using BM25 (Best Matching 25) excels at exact lexical matching and term-frequency weighting, but fails when a user phrases a query with synonyms. Combining both approaches yields superior recall and precision.

## Reciprocal Rank Fusion (RRF)
Raw BM25 scores (unbounded positive floats) and cosine similarity scores (bounded between -1 and 1) live on incompatible scales. Normalizing them with min-max scaling is brittle and sensitive to outliers.

Reciprocal Rank Fusion (RRF) solves this by ignoring raw scores and fusing only the rank positions:
`RRF_score(d) = sum(w_i / (k + rank_i(d)))`
where `k` is a smoothing constant (typically `k = 60`), `rank_i(d)` is the 1-indexed rank of document `d` in retriever `i`, and `w_i` is the weight (e.g., `alpha` for vector search and `1 - alpha` for BM25).

## HNSW Indexing in pgvector
PostgreSQL with `pgvector` supports Hierarchical Navigable Small World (HNSW) graphs via `USING hnsw (embedding vector_cosine_ops)`. HNSW provides sub-linear approximate nearest neighbor search with high recall (>98%) and low query latency (<10ms for 100k vectors) without requiring a training step like IVFFlat.
""",
    ),
    (
        "semantic_caching.md",
        """# Semantic Caching Layer

## How Semantic Caching Works
Traditional exact-match caches (like Redis key-value lookups) miss whenever a user rephrases a question, even slightly (e.g., "What is RRF?" vs "Explain Reciprocal Rank Fusion").

A Semantic Cache embeds the incoming query using the same local embedding model (`all-MiniLM-L6-v2`, 384 dimensions) and queries `pgvector` using cosine similarity (`1 - (query_embedding <=> cached_embedding)`).

## Similarity Threshold & Latency Gains
If the highest cosine similarity exceeds the configurable threshold (default `0.92`), the engine returns the cached answer immediately in under 25ms, bypassing both hybrid retrieval and LLM inference. This reduces LLM API costs and cuts p99 latency dramatically.

## Cache Invalidation & Controls
Operators can adjust the similarity threshold live between `0.80` and `0.99`, bypass the cache per request (`use_cache=false`), or clear the entire `semantic_cache` table when underlying documents are updated.
""",
    ),
    (
        "evals_and_latency_budgets.md",
        """# Automated Hallucination Evals & Latency Budgets

## Stage-by-Stage Latency Tracing
Every query is instrumented with `time.perf_counter()` across four distinct stages:
1. `embed_ms`: Local query embedding generation.
2. `cache_check_ms`: Cosine similarity lookup in `semantic_cache`.
3. `retrieval_ms`: Parallel BM25 + pgvector HNSW search and RRF fusion.
4. `llm_ttft_ms`: Groq LLM inference time.

## Strict Latency Budgets & Graceful Degradation
Production RAG systems must enforce strict SLAs. Each request accepts a `latency_budget_ms` (default `1500ms`). Before invoking the LLM, the engine checks remaining budget. If the budget is already exceeded or if Groq times out before the remaining budget expires, the engine gracefully degrades by returning the top retrieved context chunks with a `budget_exceeded=true` and `degraded=true` flag instead of failing with a 504 error.

## LLM-as-a-Judge Evaluation Metrics
To detect hallucinations automatically, an async judge LLM scores every trace on three 0.0–1.0 metrics:
- **Faithfulness**: Are all claims in the generated answer strictly supported by the retrieved context? Unsupported claims are flagged explicitly.
- **Answer Relevance**: Does the answer directly address the user's question?
- **Context Precision**: Were the top-ranked retrieved chunks actually useful for answering the query?
""",
    ),
]


async def seed_sample_documents(db: AsyncSession) -> list[Document]:
    existing = (await db.execute(select(Document))).scalars().all()
    existing_names = {d.filename for d in existing}
    created: list[Document] = []
    for fname, content in SEED_DOCUMENTS:
        if fname not in existing_names:
            doc = await ingest_document(db, fname, content.encode("utf-8"))
            created.append(doc)
    return created
