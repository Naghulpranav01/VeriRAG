import React, { useEffect, useState } from "react";
import { Upload, Database, Trash2, Sparkles } from "lucide-react";
import {
  clearCache,
  fetchCache,
  fetchDocuments,
  seedDocuments,
  uploadDocument,
} from "../api";
import { CacheEntry, DocumentItem } from "../types";

export const KnowledgeBase: React.FC = () => {
  const [docs, setDocs] = useState<DocumentItem[]>([]);
  const [cache, setCache] = useState<CacheEntry[]>([]);
  const [uploading, setUploading] = useState(false);
  const [seeding, setSeeding] = useState(false);

  const loadAll = async () => {
    const [d, c] = await Promise.all([fetchDocuments(), fetchCache()]);
    setDocs(d);
    setCache(c);
  };

  useEffect(() => {
    loadAll();
  }, []);

  const handleFileChange = async (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (!file) return;
    setUploading(true);
    try {
      await uploadDocument(file);
      await loadAll();
    } finally {
      setUploading(false);
    }
  };

  const handleSeed = async () => {
    setSeeding(true);
    try {
      await seedDocuments();
      await loadAll();
    } finally {
      setSeeding(false);
    }
  };

  const handleClearCache = async () => {
    await clearCache();
    await loadAll();
  };

  return (
    <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
      {/* Documents Panel */}
      <div className="bg-zinc-900/80 border border-zinc-800 rounded-xl p-5 space-y-4">
        <div className="flex items-center justify-between">
          <div className="flex items-center gap-2 text-sm font-semibold text-zinc-200">
            <Database className="w-4 h-4 text-emerald-400" />
            Indexed Documents ({docs.length})
          </div>
          <button
            onClick={handleSeed}
            disabled={seeding}
            className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg text-xs font-medium bg-emerald-600/20 text-emerald-300 border border-emerald-500/40 hover:bg-emerald-600/30 transition"
          >
            <Sparkles className="w-3.5 h-3.5" />
            {seeding ? "Seeding..." : "Seed Sample Docs"}
          </button>
        </div>

        <label className="flex flex-col items-center justify-center border-2 border-dashed border-zinc-700 hover:border-emerald-500/60 rounded-xl p-6 cursor-pointer transition bg-zinc-950/50">
          <Upload className="w-6 h-6 text-zinc-400 mb-2" />
          <span className="text-xs text-zinc-300 font-medium">
            {uploading ? "Chunking & Embedding..." : "Click to upload PDF, Markdown, or TXT"}
          </span>
          <input
            type="file"
            accept=".pdf,.md,.txt"
            onChange={handleFileChange}
            className="hidden"
          />
        </label>

        <div className="divide-y divide-zinc-800 border border-zinc-800 rounded-lg overflow-hidden">
          {docs.map((d) => (
            <div key={d.id} className="flex items-center justify-between px-4 py-3 text-xs">
              <div>
                <div className="font-medium text-zinc-200">{d.filename}</div>
                <div className="text-zinc-500 uppercase font-mono">{d.file_type}</div>
              </div>
              <span className="px-2.5 py-1 rounded-full bg-zinc-800 text-zinc-300 font-mono">
                {d.chunk_count} chunks
              </span>
            </div>
          ))}
          {docs.length === 0 && (
            <div className="px-4 py-6 text-center text-xs text-zinc-500">
              No documents indexed. Click "Seed Sample Docs" to get started!
            </div>
          )}
        </div>
      </div>

      {/* Semantic Cache Panel */}
      <div className="bg-zinc-900/80 border border-zinc-800 rounded-xl p-5 space-y-4">
        <div className="flex items-center justify-between">
          <div className="text-sm font-semibold text-zinc-200">
            Semantic Cache Entries ({cache.length})
          </div>
          <button
            onClick={handleClearCache}
            className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg text-xs font-medium bg-red-950/50 text-red-300 border border-red-800/60 hover:bg-red-900/50 transition"
          >
            <Trash2 className="w-3.5 h-3.5" />
            Clear Cache
          </button>
        </div>

        <div className="divide-y divide-zinc-800 border border-zinc-800 rounded-lg overflow-hidden max-h-[420px] overflow-y-auto">
          {cache.map((c) => (
            <div key={c.id} className="p-3.5 space-y-1 text-xs">
              <div className="flex items-center justify-between gap-2">
                <span className="font-medium text-zinc-200 truncate">{c.query_text}</span>
                <span className="px-2 py-0.5 rounded bg-emerald-500/20 text-emerald-300 font-mono shrink-0">
                  {c.hit_count} hits
                </span>
              </div>
              <p className="text-zinc-400 line-clamp-2">{c.answer}</p>
            </div>
          ))}
          {cache.length === 0 && (
            <div className="px-4 py-6 text-center text-xs text-zinc-500">
              Semantic cache is empty.
            </div>
          )}
        </div>
      </div>
    </div>
  );
};
