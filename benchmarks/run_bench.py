"""Benchmark script for Cold vs Semantically Cached queries and Vector vs BM25 vs Hybrid RRF."""
import json
import os
import statistics
import time
import urllib.request

BASE_URL = os.environ.get("RAG_BASE_URL", "http://localhost:8000")


def post_json(path: str, payload: dict) -> dict:
    req = urllib.request.Request(
        f"{BASE_URL}{path}",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=30) as resp:
        return json.loads(resp.read().decode("utf-8"))


def main():
    print("Seeding sample documents...")
    post_json("/api/seed", {})

    with open("evals/golden_set.json", "r", encoding="utf-8") as f:
        golden = json.load(f)[:10]

    results = []
    for mode in ["hybrid", "vector", "bm25"]:
        latencies = []
        for item in golden:
            res = post_json(
                "/api/query",
                {
                    "query": item["question"],
                    "search_mode": mode,
                    "use_cache": False,
                    "top_k": 5,
                    "latency_budget_ms": 5000,
                },
            )
            latencies.append(res["total_ms"])
        results.append(
            {
                "scenario": f"Cold ({mode.upper()})",
                "avg_ms": round(statistics.mean(latencies), 2),
                "p50_ms": round(statistics.median(latencies), 2),
                "p95_ms": round(sorted(latencies)[int(0.95 * len(latencies)) - 1], 2),
            }
        )

    # Warm semantic cache
    for item in golden:
        post_json("/api/query", {"query": item["question"], "search_mode": "hybrid", "use_cache": True})

    cached_latencies = []
    hits = 0
    for item in golden:
        res = post_json("/api/query", {"query": item["question"], "search_mode": "hybrid", "use_cache": True})
        cached_latencies.append(res["total_ms"])
        if res["cache_hit"]:
            hits += 1

    results.append(
        {
            "scenario": f"Semantic Cache HIT ({hits}/{len(golden)})",
            "avg_ms": round(statistics.mean(cached_latencies), 2),
            "p50_ms": round(statistics.median(cached_latencies), 2),
            "p95_ms": round(sorted(cached_latencies)[int(0.95 * len(cached_latencies)) - 1], 2),
        }
    )

    md_lines = [
        "# RAG Engine Benchmarks\n",
        "| Scenario | Avg Latency (ms) | p50 (ms) | p95 (ms) |",
        "| --- | ---: | ---: | ---: |",
    ]
    for r in results:
        md_lines.append(f"| {r['scenario']} | {r['avg_ms']} | {r['p50_ms']} | {r['p95_ms']} |")

    with open("BENCHMARKS.md", "w", encoding="utf-8") as f:
        f.write("\n".join(md_lines) + "\n")

    print("\n".join(md_lines))


if __name__ == "__main__":
    main()
