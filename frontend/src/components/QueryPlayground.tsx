import React, { useState } from "react";
import {
  Zap,
  Search,
  ShieldCheck,
  ChevronDown,
  ChevronUp,
  AlertTriangle,
  Send,
  Sliders,
} from "lucide-react";
import { runQuery, runSingleEval } from "../api";
import { EvalResult, QueryResponse } from "../types";

export const QueryPlayground: React.FC = () => {
  const [query, setQuery] = useState("How does Reciprocal Rank Fusion combine BM25 and vector search?");
  const [searchMode, setSearchMode] = useState<"hybrid" | "vector" | "bm25">("hybrid");
  const [useCache, setUseCache] = useState(true);
  const [cacheThreshold, setCacheThreshold] = useState(0.92);
  const [topK, setTopK] = useState(5);
  const [alpha, setAlpha] = useState(0.5);
  const [latencyBudgetMs, setLatencyBudgetMs] = useState(1500);

  const [loading, setLoading] = useState(false);
  const [result, setResult] = useState<QueryResponse | null>(null);
  const [evalLoading, setEvalLoading] = useState(false);
  const [evalResult, setEvalResult] = useState<EvalResult | null>(null);
  const [inspectorOpen, setInspectorOpen] = useState(true);
  const [error, setError] = useState<string | null>(null);

  const handleSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!query.trim()) return;
    setLoading(true);
    setError(null);
    setEvalResult(null);
    try {
      const res = await runQuery({
        query,
        search_mode: searchMode,
        use_cache: useCache,
        cache_threshold: cacheThreshold,
        top_k: topK,
        rrf_k: 60,
        alpha,
        latency_budget_ms: latencyBudgetMs,
      });
      setResult(res);
    } catch (err: any) {
      setError(err.message || "Query failed");
    } finally {
      setLoading(false);
    }
  };

  const handleEval = async () => {
    if (!result) return;
    setEvalLoading(true);
    try {
      const ev = await runSingleEval(result.trace_id);
      setEvalResult(ev);
    } catch (err: any) {
      setError(err.message || "Eval failed");
    } finally {
      setEvalLoading(false);
    }
  };

  return (
    <div className="grid grid-cols-1 lg:grid-cols-4 gap-6">
      {/* Side Control Panel */}
      <div className="lg:col-span-1 bg-zinc-900/80 border border-zinc-800 rounded-xl p-5 space-y-5 h-fit">
        <div className="flex items-center gap-2 text-sm font-semibold text-zinc-200 border-b border-zinc-800 pb-3">
          <Sliders className="w-4 h-4 text-emerald-400" />
          Pipeline Controls
        </div>

        <div>
          <label className="block text-xs font-medium text-zinc-400 mb-2">Search Mode</label>
          <div className="grid grid-cols-3 gap-1 bg-zinc-950 p-1 rounded-lg border border-zinc-800">
            {(["hybrid", "vector", "bm25"] as const).map((m) => (
              <button
                key={m}
                type="button"
                onClick={() => setSearchMode(m)}
                className={`py-1.5 text-xs font-medium rounded-md capitalize transition ${
                  searchMode === m
                    ? "bg-emerald-500/20 text-emerald-300 border border-emerald-500/40"
                    : "text-zinc-400 hover:text-zinc-200"
                }`}
              >
                {m}
              </button>
            ))}
          </div>
        </div>

        <div className="flex items-center justify-between">
          <span className="text-xs font-medium text-zinc-300">Semantic Cache</span>
          <button
            type="button"
            onClick={() => setUseCache(!useCache)}
            className={`px-3 py-1 rounded-full text-xs font-semibold transition ${
              useCache
                ? "bg-emerald-500/20 text-emerald-300 border border-emerald-500/40"
                : "bg-zinc-800 text-zinc-400"
            }`}
          >
            {useCache ? "ON" : "OFF"}
          </button>
        </div>

        <div>
          <div className="flex justify-between text-xs text-zinc-400 mb-1">
            <span>Cache Threshold</span>
            <span className="font-mono text-zinc-200">{cacheThreshold.toFixed(2)}</span>
          </div>
          <input
            type="range"
            min={0.8}
            max={0.99}
            step={0.01}
            value={cacheThreshold}
            onChange={(e) => setCacheThreshold(parseFloat(e.target.value))}
            className="w-full accent-emerald-500"
          />
        </div>

        <div>
          <div className="flex justify-between text-xs text-zinc-400 mb-1">
            <span>RRF Alpha (Vector Weight)</span>
            <span className="font-mono text-zinc-200">{alpha.toFixed(2)}</span>
          </div>
          <input
            type="range"
            min={0}
            max={1}
            step={0.05}
            value={alpha}
            onChange={(e) => setAlpha(parseFloat(e.target.value))}
            className="w-full accent-emerald-500"
          />
        </div>

        <div>
          <div className="flex justify-between text-xs text-zinc-400 mb-1">
            <span>Top-K Chunks</span>
            <span className="font-mono text-zinc-200">{topK}</span>
          </div>
          <input
            type="range"
            min={1}
            max={15}
            step={1}
            value={topK}
            onChange={(e) => setTopK(parseInt(e.target.value, 10))}
            className="w-full accent-emerald-500"
          />
        </div>

        <div>
          <label className="block text-xs font-medium text-zinc-400 mb-1">
            Latency Budget (ms)
          </label>
          <input
            type="number"
            min={100}
            max={30000}
            step={100}
            value={latencyBudgetMs}
            onChange={(e) => setLatencyBudgetMs(parseInt(e.target.value, 10) || 1500)}
            className="w-full bg-zinc-950 border border-zinc-800 rounded-lg px-3 py-1.5 text-sm font-mono text-zinc-200 focus:outline-none focus:border-emerald-500"
          />
        </div>
      </div>

      {/* Main Playground */}
      <div className="lg:col-span-3 space-y-5">
        <form onSubmit={handleSubmit} className="flex gap-3">
          <div className="relative flex-1">
            <Search className="w-4 h-4 text-zinc-500 absolute left-3.5 top-3.5" />
            <input
              type="text"
              value={query}
              onChange={(e) => setQuery(e.target.value)}
              placeholder="Ask a technical question about your indexed knowledge base..."
              className="w-full bg-zinc-900 border border-zinc-800 rounded-xl pl-10 pr-4 py-3 text-sm text-zinc-100 placeholder-zinc-500 focus:outline-none focus:border-emerald-500"
            />
          </div>
          <button
            type="submit"
            disabled={loading}
            className="px-5 py-3 bg-emerald-600 hover:bg-emerald-500 disabled:opacity-50 text-white text-sm font-medium rounded-xl flex items-center gap-2 transition"
          >
            <Send className="w-4 h-4" />
            {loading ? "Running..." : "Query"}
          </button>
        </form>

        {error && (
          <div className="bg-red-950/50 border border-red-800 text-red-300 px-4 py-3 rounded-xl text-sm">
            {error}
          </div>
        )}

        {result && (
          <div className="space-y-4">
            {/* Answer Card */}
            <div className="bg-zinc-900/80 border border-zinc-800 rounded-xl p-5 space-y-4">
              <div className="flex flex-wrap items-center justify-between gap-3 border-b border-zinc-800 pb-3">
                <div className="flex items-center gap-2">
                  {result.cache_hit ? (
                    <span className="inline-flex items-center gap-1.5 px-2.5 py-1 rounded-full text-xs font-semibold bg-emerald-500/20 text-emerald-300 border border-emerald-500/40">
                      <Zap className="w-3.5 h-3.5" />
                      CACHE HIT ({result.total_ms}ms)
                    </span>
                  ) : (
                    <span className="inline-flex items-center gap-1.5 px-2.5 py-1 rounded-full text-xs font-semibold bg-zinc-800 text-zinc-300 border border-zinc-700">
                      CACHE MISS ({result.total_ms}ms)
                    </span>
                  )}
                  {result.budget_exceeded && (
                    <span className="inline-flex items-center gap-1 px-2.5 py-1 rounded-full text-xs font-semibold bg-amber-500/20 text-amber-300 border border-amber-500/40">
                      <AlertTriangle className="w-3.5 h-3.5" />
                      {result.degraded ? "DEGRADED (BUDGET)" : "BUDGET EXCEEDED"}
                    </span>
                  )}
                  {result.cache_similarity !== null && result.cache_similarity !== undefined && (
                    <span className="text-xs font-mono text-zinc-400">
                      sim: {result.cache_similarity.toFixed(3)}
                    </span>
                  )}
                </div>

                <div className="flex items-center gap-3 text-xs font-mono text-zinc-400">
                  <span>embed: {result.embed_ms}ms</span>
                  <span>cache: {result.cache_check_ms}ms</span>
                  <span>ret: {result.retrieval_ms}ms</span>
                  <span>llm: {result.llm_ttft_ms}ms</span>
                </div>
              </div>

              <div className="text-sm text-zinc-200 leading-relaxed whitespace-pre-wrap">
                {result.answer}
              </div>

              <div className="flex items-center justify-between pt-2">
                <button
                  type="button"
                  onClick={handleEval}
                  disabled={evalLoading}
                  className="inline-flex items-center gap-2 px-3.5 py-1.5 rounded-lg text-xs font-medium bg-indigo-600/20 text-indigo-300 border border-indigo-500/40 hover:bg-indigo-600/30 transition"
                >
                  <ShieldCheck className="w-4 h-4" />
                  {evalLoading ? "Evaluating..." : "Run Hallucination Check"}
                </button>
                <span className="text-xs font-mono text-zinc-500">trace_id: #{result.trace_id}</span>
              </div>

              {evalResult && (
                <div className="bg-zinc-950 border border-zinc-800 rounded-lg p-4 space-y-2">
                  <div className="grid grid-cols-3 gap-4 text-center">
                    <div>
                      <div className="text-xs text-zinc-400">Faithfulness</div>
                      <div className="text-lg font-bold font-mono text-emerald-400">
                        {(evalResult.faithfulness_score * 100).toFixed(0)}%
                      </div>
                    </div>
                    <div>
                      <div className="text-xs text-zinc-400">Answer Relevance</div>
                      <div className="text-lg font-bold font-mono text-sky-400">
                        {(evalResult.answer_relevance_score * 100).toFixed(0)}%
                      </div>
                    </div>
                    <div>
                      <div className="text-xs text-zinc-400">Context Precision</div>
                      <div className="text-lg font-bold font-mono text-purple-400">
                        {(evalResult.context_precision_score * 100).toFixed(0)}%
                      </div>
                    </div>
                  </div>
                  <p className="text-xs text-zinc-400 pt-1">{evalResult.reasoning}</p>
                  {evalResult.flagged_claims.length > 0 && (
                    <div className="text-xs text-red-400 bg-red-950/30 p-2 rounded border border-red-900/50">
                      <strong>Flagged Claims:</strong> {evalResult.flagged_claims.join(" | ")}
                    </div>
                  )}
                </div>
              )}
            </div>

            {/* Collapsible Retrieval Inspector */}
            <div className="bg-zinc-900/80 border border-zinc-800 rounded-xl overflow-hidden">
              <button
                type="button"
                onClick={() => setInspectorOpen(!inspectorOpen)}
                className="w-full flex items-center justify-between px-5 py-3 text-xs font-semibold text-zinc-300 hover:bg-zinc-800/40 transition"
              >
                <span>Retrieval Inspector ({result.chunks.length} chunks)</span>
                {inspectorOpen ? <ChevronUp className="w-4 h-4" /> : <ChevronDown className="w-4 h-4" />}
              </button>
              {inspectorOpen && (
                <div className="divide-y divide-zinc-800 border-t border-zinc-800">
                  {result.chunks.map((c, idx) => (
                    <div key={c.chunk_id} className="p-4 space-y-2">
                      <div className="flex flex-wrap items-center justify-between gap-2 text-xs">
                        <span className="font-mono text-emerald-400 font-semibold">
                          [{idx + 1}] {c.doc_name} (p.{c.page_num})
                          {c.section_header ? ` — ${c.section_header}` : ""}
                        </span>
                        <div className="flex items-center gap-3 font-mono text-zinc-400">
                          <span>
                            Vector: {c.vector_score !== null && c.vector_score !== undefined ? c.vector_score.toFixed(3) : "—"} (
                            #{c.vector_rank ?? "—"})
                          </span>
                          <span>
                            BM25: {c.bm25_score !== null && c.bm25_score !== undefined ? c.bm25_score.toFixed(2) : "—"} (
                            #{c.bm25_rank ?? "—"})
                          </span>
                          <span className="text-sky-400 font-semibold">
                            RRF: {c.rrf_score.toFixed(5)}
                          </span>
                        </div>
                      </div>
                      <p className="text-xs text-zinc-300 leading-relaxed">{c.content}</p>
                    </div>
                  ))}
                </div>
              )}
            </div>
          </div>
        )}
      </div>
    </div>
  );
};
