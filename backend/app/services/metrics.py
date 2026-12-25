from prometheus_client import Counter, Gauge, Histogram

rag_requests_total = Counter(
    "rag_requests_total",
    "Total RAG query requests",
    ["search_mode", "cache_hit", "degraded"],
)

rag_cache_hits_total = Counter(
    "rag_cache_hits_total",
    "Total semantic cache hits",
)

rag_latency_ms = Histogram(
    "rag_latency_ms",
    "End-to-end RAG query latency in milliseconds",
    buckets=[10, 25, 50, 100, 250, 500, 1000, 1500, 3000, 5000],
)

rag_faithfulness_score = Gauge(
    "rag_faithfulness_score",
    "Latest evaluated faithfulness score",
)
