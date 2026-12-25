export interface RetrievedChunk {
  chunk_id: number;
  doc_name: string;
  page_num: number;
  section_header?: string | null;
  content: string;
  bm25_rank?: number | null;
  bm25_score?: number | null;
  vector_rank?: number | null;
  vector_score?: number | null;
  rrf_score: number;
}

export interface QueryResponse {
  trace_id: number;
  query: string;
  answer: string;
  search_mode: string;
  cache_hit: boolean;
  cache_similarity?: number | null;
  matched_cache_query?: string | null;
  budget_ms: number;
  budget_exceeded: boolean;
  degraded: boolean;
  embed_ms: number;
  cache_check_ms: number;
  retrieval_ms: number;
  llm_ttft_ms: number;
  total_ms: number;
  chunks: RetrievedChunk[];
}

export interface EvalResult {
  trace_id?: number | null;
  faithfulness_score: number;
  answer_relevance_score: number;
  context_precision_score: number;
  flagged_claims: string[];
  reasoning: string;
}

export interface BatchEvalModeSummary {
  search_mode: string;
  avg_faithfulness: number;
  avg_answer_relevance: number;
  avg_context_precision: number;
  avg_latency_ms: number;
  p50_latency_ms: number;
  p95_latency_ms: number;
  cache_hit_rate: number;
  total_questions: number;
  flagged_examples: {
    question: string;
    answer: string;
    flagged_claims: string[];
    reasoning: string;
  }[];
}

export interface TraceItem {
  id: number;
  query_text: string;
  answer: string;
  search_mode: string;
  cache_hit: boolean;
  cache_similarity?: number | null;
  matched_cache_query?: string | null;
  budget_ms: number;
  budget_exceeded: boolean;
  degraded: boolean;
  embed_ms: number;
  cache_check_ms: number;
  retrieval_ms: number;
  llm_ttft_ms: number;
  total_ms: number;
  faithfulness_score?: number | null;
  answer_relevance_score?: number | null;
  context_precision_score?: number | null;
  eval_reasoning?: string | null;
  flagged_claims: string[];
  created_at: string;
}

export interface DocumentItem {
  id: number;
  filename: string;
  file_type: string;
  chunk_count: number;
  created_at: string;
}

export interface CacheEntry {
  id: number;
  query_text: string;
  answer: string;
  hit_count: number;
  created_at: string;
  last_hit_at?: string | null;
}
