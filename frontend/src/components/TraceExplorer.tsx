import React, { useEffect, useState } from "react";
import { RefreshCw } from "lucide-react";
import {
  BarChart,
  Bar,
  XAxis,
  YAxis,
  Tooltip,
  ResponsiveContainer,
  Legend,
} from "recharts";
import { fetchTraces } from "../api";
import { TraceItem } from "../types";

export const TraceExplorer: React.FC = () => {
  const [traces, setTraces] = useState<TraceItem[]>([]);
  const [filter, setFilter] = useState<"all" | "hit" | "miss" | "budget">("all");
  const [loading, setLoading] = useState(false);

  const load = async () => {
    setLoading(true);
    try {
      const data = await fetchTraces();
      setTraces(data);
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    load();
  }, []);

  const filtered = traces.filter((t) => {
    if (filter === "hit") return t.cache_hit;
    if (filter === "miss") return !t.cache_hit;
    if (filter === "budget") return t.budget_exceeded;
    return true;
  });

  const waterfallData = filtered.slice(0, 12).map((t) => ({
    name: `#${t.id}`,
    Embed: t.embed_ms,
    Cache: t.cache_check_ms,
    Retrieval: t.retrieval_ms,
    "Groq LLM": t.llm_ttft_ms,
  }));

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-4">
        <div className="flex items-center gap-2">
          {(["all", "hit", "miss", "budget"] as const).map((f) => (
            <button
              key={f}
              onClick={() => setFilter(f)}
              className={`px-3 py-1.5 rounded-lg text-xs font-medium uppercase transition ${
                filter === f
                  ? "bg-emerald-500/20 text-emerald-300 border border-emerald-500/40"
                  : "bg-zinc-900 text-zinc-400 border border-zinc-800 hover:text-zinc-200"
              }`}
            >
              {f === "budget" ? "Budget Exceeded" : f}
            </button>
          ))}
        </div>
        <button
          onClick={load}
          disabled={loading}
          className="inline-flex items-center gap-2 px-3 py-1.5 rounded-lg text-xs font-medium bg-zinc-900 border border-zinc-800 text-zinc-300 hover:bg-zinc-800"
        >
          <RefreshCw className={`w-3.5 h-3.5 ${loading ? "animate-spin" : ""}`} />
          Refresh
        </button>
      </div>

      {/* Latency Waterfall Chart */}
      <div className="bg-zinc-900/80 border border-zinc-800 rounded-xl p-5">
        <h3 className="text-sm font-semibold text-zinc-200 mb-4">
          Stage-by-Stage Latency Waterfall (ms)
        </h3>
        <div className="h-64">
          <ResponsiveContainer width="100%" height="100%">
            <BarChart data={waterfallData} layout="vertical">
              <XAxis type="number" stroke="#71717a" fontSize={12} />
              <YAxis dataKey="name" type="category" stroke="#71717a" fontSize={12} width={50} />
              <Tooltip
                contentStyle={{ backgroundColor: "#18181b", borderColor: "#27272a", fontSize: 12 }}
              />
              <Legend />
              <Bar dataKey="Embed" stackId="a" fill="#10b981" />
              <Bar dataKey="Cache" stackId="a" fill="#06b6d4" />
              <Bar dataKey="Retrieval" stackId="a" fill="#6366f1" />
              <Bar dataKey="Groq LLM" stackId="a" fill="#f59e0b" />
            </BarChart>
          </ResponsiveContainer>
        </div>
      </div>

      {/* Traces Table */}
      <div className="bg-zinc-900/80 border border-zinc-800 rounded-xl overflow-hidden">
        <div className="overflow-x-auto">
          <table className="w-full text-left text-xs">
            <thead className="bg-zinc-950 text-zinc-400 border-b border-zinc-800">
              <tr>
                <th className="px-4 py-3">ID</th>
                <th className="px-4 py-3">Query</th>
                <th className="px-4 py-3">Mode</th>
                <th className="px-4 py-3">Status</th>
                <th className="px-4 py-3">Total (ms)</th>
                <th className="px-4 py-3">Faithfulness</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-zinc-800">
              {filtered.map((t) => (
                <tr key={t.id} className="hover:bg-zinc-800/30">
                  <td className="px-4 py-3 font-mono text-zinc-400">#{t.id}</td>
                  <td className="px-4 py-3 text-zinc-200 max-w-md truncate">{t.query_text}</td>
                  <td className="px-4 py-3 font-mono uppercase text-zinc-400">{t.search_mode}</td>
                  <td className="px-4 py-3">
                    {t.budget_exceeded ? (
                      <span className="px-2 py-0.5 rounded bg-amber-500/20 text-amber-300 font-semibold">
                        BUDGET EXCEEDED
                      </span>
                    ) : t.cache_hit ? (
                      <span className="px-2 py-0.5 rounded bg-emerald-500/20 text-emerald-300 font-semibold">
                        HIT
                      </span>
                    ) : (
                      <span className="px-2 py-0.5 rounded bg-zinc-800 text-zinc-300 font-semibold">
                        MISS
                      </span>
                    )}
                  </td>
                  <td className="px-4 py-3 font-mono text-zinc-200">{t.total_ms} ms</td>
                  <td className="px-4 py-3 font-mono text-emerald-400">
                    {t.faithfulness_score !== null && t.faithfulness_score !== undefined
                      ? `${(t.faithfulness_score * 100).toFixed(0)}%`
                      : "—"}
                  </td>
                </tr>
              ))}
              {filtered.length === 0 && (
                <tr>
                  <td colSpan={6} className="px-4 py-8 text-center text-zinc-500">
                    No traces found. Run a query in the Playground!
                  </td>
                </tr>
              )}
            </tbody>
          </table>
        </div>
      </div>
    </div>
  );
};
