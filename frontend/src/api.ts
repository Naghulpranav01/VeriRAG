import {
  BatchEvalModeSummary,
  CacheEntry,
  DocumentItem,
  EvalResult,
  QueryResponse,
  TraceItem,
} from "./types";

const BASE = "";

export async function runQuery(payload: {
  query: string;
  search_mode: "hybrid" | "vector" | "bm25";
  use_cache: boolean;
  cache_threshold: number;
  top_k: number;
  rrf_k: number;
  alpha: number;
  latency_budget_ms: number;
}): Promise<QueryResponse> {
  const res = await fetch(`${BASE}/api/query`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  if (!res.ok) throw new Error(await res.text());
  return res.json();
}

export async function runSingleEval(traceId: number): Promise<EvalResult> {
  const res = await fetch(`${BASE}/api/eval/single`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ trace_id: traceId }),
  });
  if (!res.ok) throw new Error(await res.text());
  return res.json();
}

export async function runBatchEval(): Promise<{ summaries: BatchEvalModeSummary[] }> {
  const res = await fetch(`${BASE}/api/eval/batch`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ search_modes: ["hybrid", "vector", "bm25"], use_cache: false, top_k: 5 }),
  });
  if (!res.ok) throw new Error(await res.text());
  return res.json();
}

export async function fetchTraces(): Promise<TraceItem[]> {
  const res = await fetch(`${BASE}/api/traces?limit=50`);
  if (!res.ok) throw new Error(await res.text());
  return res.json();
}

export async function fetchDocuments(): Promise<DocumentItem[]> {
  const res = await fetch(`${BASE}/api/documents`);
  if (!res.ok) throw new Error(await res.text());
  return res.json();
}

export async function seedDocuments(): Promise<DocumentItem[]> {
  const res = await fetch(`${BASE}/api/seed`, { method: "POST" });
  if (!res.ok) throw new Error(await res.text());
  return res.json();
}

export async function uploadDocument(file: File): Promise<DocumentItem> {
  const formData = new FormData();
  formData.append("file", file);
  const res = await fetch(`${BASE}/api/ingest`, {
    method: "POST",
    body: formData,
  });
  if (!res.ok) throw new Error(await res.text());
  return res.json();
}

export async function fetchCache(): Promise<CacheEntry[]> {
  const res = await fetch(`${BASE}/api/cache`);
  if (!res.ok) throw new Error(await res.text());
  return res.json();
}

export async function clearCache(): Promise<{ deleted: number }> {
  const res = await fetch(`${BASE}/api/cache`, { method: "DELETE" });
  if (!res.ok) throw new Error(await res.text());
  return res.json();
}
