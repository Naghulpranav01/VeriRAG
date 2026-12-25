# Production RAG Engine with Semantic Caching, Hybrid Search, Automated Hallucination Evals & Latency Budgets

A high-performance Retrieval-Augmented Generation (RAG) engine built with **FastAPI**, **PostgreSQL + `pgvector` (HNSW)**, **local `sentence-transformers` embeddings**, **Groq LLM inference**, and a dark-mode **React Observability & Evaluation Console**.

## Architecture

```mermaid
flowchart LR
    Q[User Query] --> E[Local Embedder\nall-MiniLM-L6-v2]
    E --> C{Semantic Cache\npgvector Cosine >= 0.92}
    C -- HIT (<25ms) --> R[Return Cached Answer]
    C -- MISS --> H[Parallel Hybrid Retrieval]
    H --> V[Dense Vector Search\npgvector HNSW]
    H --> B[Sparse Keyword Search\nBM25Okapi]
    V --> RRF[Reciprocal Rank Fusion\nRRF]
    B --> RRF
    RRF --> LB{Latency Budget\nCheck}
    LB -- Within Budget --> G[Groq LLM\nllama-3.3-70b-versatile]
    LB -- Exceeded / Timeout --> D[Graceful Degradation\nTop Chunks Fallback]
    G --> S[Store in Semantic Cache\n& QueryTrace]
    S --> EV[Async LLM-as-a-Judge\nFaithfulness / Relevance / Precision]
```

## Key Design Trade-offs
- **Reciprocal Rank Fusion (RRF) over raw score summing:** BM25 scores are unbounded positive floats while cosine similarity lies in `[-1, 1]`. RRF fuses rank positions (`1 / (k + rank)`), eliminating brittle min-max normalization.
- **Local Embeddings (`all-MiniLM-L6-v2`) + `pgvector` HNSW:** Zero embedding API cost, deterministic `<15ms` query embedding, and sub-linear approximate nearest neighbor search without IVFFlat training overhead.
- **Strict Latency Budgets:** Every stage is timed with `time.perf_counter()`. If remaining budget is exhausted, the engine degrades gracefully instead of throwing 504 timeouts.

## Quick Start

1. **Configure environment:**
   ```bash
   cp .env.example .env
   # Add your free Groq API key from https://console.groq.com
   ```

2. **Start all services:**
   ```bash
   docker compose up --build
   ```

3. **Open the Observability Console:**
   - **Dashboard:** http://localhost:3000
   - **FastAPI Docs:** http://localhost:8000/docs
   - **Prometheus Metrics:** http://localhost:8000/metrics

4. **Seed & Benchmark:**
   - Click **"Seed Sample Docs"** in the **Knowledge Base & Cache** tab.
   - Run `python benchmarks/run_bench.py` to generate `BENCHMARKS.md`.
