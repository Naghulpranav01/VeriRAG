import React, { useState } from "react";
import { Terminal, Activity, ShieldAlert, Database } from "lucide-react";
import { QueryPlayground } from "./components/QueryPlayground";
import { TraceExplorer } from "./components/TraceExplorer";
import { EvalDashboard } from "./components/EvalDashboard";
import { KnowledgeBase } from "./components/KnowledgeBase";

type Tab = "playground" | "traces" | "evals" | "kb";

export default function App() {
  const [tab, setTab] = useState<Tab>("playground");

  const tabs: { id: Tab; label: string; icon: React.ReactNode }[] = [
    { id: "playground", label: "Query Playground", icon: <Terminal className="w-4 h-4" /> },
    { id: "traces", label: "Latency & Traces", icon: <Activity className="w-4 h-4" /> },
    { id: "evals", label: "Hallucination Evals", icon: <ShieldAlert className="w-4 h-4" /> },
    { id: "kb", label: "Knowledge Base & Cache", icon: <Database className="w-4 h-4" /> },
  ];

  return (
    <div className="min-h-screen bg-zinc-950 text-zinc-100 flex flex-col">
      <header className="border-b border-zinc-800 bg-zinc-950/90 backdrop-blur sticky top-0 z-20">
        <div className="max-w-7xl mx-auto px-6 h-16 flex items-center justify-between">
          <div className="flex items-center gap-3">
            <div className="w-2.5 h-2.5 rounded-full bg-emerald-400 animate-pulse" />
            <span className="font-bold tracking-tight text-sm md:text-base">
              RAG Engine <span className="text-zinc-500 font-normal">// Observability Console</span>
            </span>
          </div>

          <nav className="flex items-center gap-1">
            {tabs.map((t) => (
              <button
                key={t.id}
                onClick={() => setTab(t.id)}
                className={`flex items-center gap-2 px-3.5 py-2 rounded-lg text-xs font-medium transition ${
                  tab === t.id
                    ? "bg-zinc-800 text-emerald-300 border border-zinc-700"
                    : "text-zinc-400 hover:text-zinc-200 hover:bg-zinc-900"
                }`}
              >
                {t.icon}
                <span className="hidden sm:inline">{t.label}</span>
              </button>
            ))}
          </nav>
        </div>
      </header>

      <main className="flex-1 max-w-7xl w-full mx-auto px-6 py-6">
        {tab === "playground" && <QueryPlayground />}
        {tab === "traces" && <TraceExplorer />}
        {tab === "evals" && <EvalDashboard />}
        {tab === "kb" && <KnowledgeBase />}
      </main>
    </div>
  );
}
