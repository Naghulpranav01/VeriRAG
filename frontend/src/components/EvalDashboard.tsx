import React, { useState } from "react";
import { Play, AlertOctagon } from "lucide-react";
import {
  BarChart,
  Bar,
  XAxis,
  YAxis,
  Tooltip,
  ResponsiveContainer,
  Legend,
} from "recharts";
import { runBatchEval } from "../api";
import { BatchEvalModeSummary } from "../types";

export const EvalDashboard: React.FC = () => {
  const [loading, setLoading] = useState(false);
  const [summaries, setSummaries] = useState<BatchEvalModeSummary[]>([]);
  const [error, setError] = useState<string | null>(null);

  const handleRun = async () => {
    setLoading(true);
    setError(null);
    try {
      const res = await runBatchEval();
      setSummaries(res.summaries);
    } catch (err: any) {
      setError(err.message || "Batch evaluation failed");
    } finally {
      setLoading(false);
    }
  };

  const qualityChartData = summaries.map((s) => ({
    mode: s.search_mode.toUpperCase(),
    Faithfulness: +(s.avg_faithfulness * 100).toFixed(1),
    "Answer Relevance": +(s.avg_answer_relevance * 100).toFixed(1),
    "Context Precision": +(s.avg_context_precision * 100).toFixed(1),
  }));

  const latencyChartData = summaries.map((s) => ({
    mode: s.search_mode.toUpperCase(),
    p50: s.p50_latency_ms,
    p95: s.p95_latency_ms,
  }));

  const allFlagged = summaries.flatMap((s) =>
    s.flagged_examples.map((ex) => ({ ...ex, mode: s.search_mode }))
  );

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-4 bg-zinc-900/80 border border-zinc-800 rounded-xl p-5">
        <div>
          <h2 className="text-sm font-semibold text-zinc-100">
            Golden Dataset Hallucination & Retrieval Benchmark
          </h2>
          <p className="text-xs text-zinc-400 mt-1">
            Evaluates <code className="text-emerald-400">evals/golden_set.json</code> across Hybrid
            (RRF), Vector Only, and BM25 Only using LLM-as-a-Judge.
          </p>
        </div>
        <button
          onClick={handleRun}
          disabled={loading}
          className="inline-flex items-center gap-2 px-4 py-2.5 rounded-xl bg-emerald-600 hover:bg-emerald-500 disabled:opacity-50 text-white text-xs font-semibold transition"
        >
          <Play className="w-4 h-4" />
          {loading ? "Running Golden Eval Suite..." : "Run Golden Eval Suite"}
        </button>
      </div>

      {error && (
        <div className="bg-red-950/50 border border-red-800 text-red-300 px-4 py-3 rounded-xl text-sm">
          {error}
        </div>
      )}

      {summaries.length > 0 && (
        <>
          <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
            <div className="bg-zinc-900/80 border border-zinc-800 rounded-xl p-5">
              <h3 className="text-sm font-semibold text-zinc-200 mb-4">
                RAG Quality Metrics (%)
              </h3>
              <div className="h-64">
                <ResponsiveContainer width="100%" height="100%">
                  <BarChart data={qualityChartData}>
                    <XAxis dataKey="mode" stroke="#71717a" fontSize={12} />
                    <YAxis domain={[0, 100]} stroke="#71717a" fontSize={12} />
                    <Tooltip
                      contentStyle={{ backgroundColor: "#18181b", borderColor: "#27272a", fontSize: 12 }}
                    />
                    <Legend />
                    <Bar dataKey="Faithfulness" fill="#10b981" radius={[4, 4, 0, 0]} />
                    <Bar dataKey="Answer Relevance" fill="#38bdf8" radius={[4, 4, 0, 0]} />
                    <Bar dataKey="Context Precision" fill="#a855f7" radius={[4, 4, 0, 0]} />
                  </BarChart>
                </ResponsiveContainer>
              </div>
            </div>

            <div className="bg-zinc-900/80 border border-zinc-800 rounded-xl p-5">
              <h3 className="text-sm font-semibold text-zinc-200 mb-4">
                Latency Distribution: p50 vs p95 (ms)
              </h3>
              <div className="h-64">
                <ResponsiveContainer width="100%" height="100%">
                  <BarChart data={latencyChartData}>
                    <XAxis dataKey="mode" stroke="#71717a" fontSize={12} />
                    <YAxis stroke="#71717a" fontSize={12} />
                    <Tooltip
                      contentStyle={{ backgroundColor: "#18181b", borderColor: "#27272a", fontSize: 12 }}
                    />
                    <Legend />
                    <Bar dataKey="p50" fill="#06b6d4" radius={[4, 4, 0, 0]} />
                    <Bar dataKey="p95" fill="#f59e0b" radius={[4, 4, 0, 0]} />
                  </BarChart>
                </ResponsiveContainer>
              </div>
            </div>
          </div>

          {/* Flagged Hallucinations */}
          <div className="bg-zinc-900/80 border border-zinc-800 rounded-xl p-5 space-y-3">
            <div className="flex items-center gap-2 text-sm font-semibold text-zinc-200">
              <AlertOctagon className="w-4 h-4 text-red-400" />
              Flagged Hallucinated Claims ({allFlagged.length})
            </div>
            {allFlagged.length === 0 ? (
              <p className="text-xs text-emerald-400">
                No hallucinated claims flagged across the golden dataset!
              </p>
            ) : (
              <div className="space-y-3">
                {allFlagged.map((item, idx) => (
                  <div
                    key={idx}
                    className="bg-zinc-950 border border-red-900/40 rounded-lg p-4 space-y-1.5 text-xs"
                  >
                    <div className="flex items-center justify-between">
                      <span className="font-semibold text-zinc-200">{item.question}</span>
                      <span className="uppercase font-mono text-zinc-400">{item.mode}</span>
                    </div>
                    <div className="text-red-400">
                      <strong>Flagged:</strong> {item.flagged_claims.join(" | ")}
                    </div>
                    <div className="text-zinc-400">{item.reasoning}</div>
                  </div>
                ))}
              </div>
            )}
          </div>
        </>
      )}
    </div>
  );
};
