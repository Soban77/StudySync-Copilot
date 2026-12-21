import { useEffect, useState } from "react";
import { ArrowLeft, LoaderCircle, RefreshCw } from "lucide-react";
import { api } from "./api";
import type { RoomUsageRollup, UsageSummary } from "./types";

const formatTokens = (value: number) => value.toLocaleString();
const formatUsd = (value: number) => `$${value.toFixed(4)}`;

export default function AdminUsageDashboard({ onBack }: { onBack: () => void }) {
  const [summary, setSummary] = useState<UsageSummary | null>(null);
  const [rooms, setRooms] = useState<RoomUsageRollup[]>([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState("");

  async function load() {
    setLoading(true);
    setError("");
    try {
      const [nextSummary, nextRooms] = await Promise.all([
        api<UsageSummary>("/api/admin/usage/summary"),
        api<RoomUsageRollup[]>("/api/admin/usage/rooms"),
      ]);
      setSummary(nextSummary);
      setRooms(nextRooms);
    } catch (caught) {
      setError(caught instanceof Error ? caught.message : "Usage data could not be loaded.");
    } finally {
      setLoading(false);
    }
  }

  useEffect(() => { void load(); }, []);

  return (
    <main className="usage-dashboard">
      <header className="usage-dashboard-header">
        <button className="usage-back" onClick={onBack}><ArrowLeft size={16} /> Back to StudySpace</button>
        <div><span className="usage-eyebrow">ADMIN OVERVIEW</span><h1>Study Copilot usage</h1><p>Token consumption and estimated model spend across rooms.</p></div>
        <button className="usage-refresh" onClick={() => void load()} disabled={loading} aria-label="Refresh usage">
          {loading ? <LoaderCircle className="spin" size={16} /> : <RefreshCw size={16} />} Refresh
        </button>
      </header>
      {error && <div className="usage-error" role="alert">{error}</div>}
      {loading && !summary ? <div className="usage-loading"><LoaderCircle className="spin" size={18} /> Loading usage totals…</div> : summary && <>
        <section className="usage-kpis" aria-label="Overall usage">
          <article><span>Estimated spend</span><strong>{formatUsd(summary.totals.estimatedUsd)}</strong><small>{formatTokens(summary.totals.calls)} model calls</small></article>
          <article><span>Input tokens</span><strong>{formatTokens(summary.totals.inputTokens)}</strong><small>{formatTokens(summary.totals.cachedTokens)} cached</small></article>
          <article><span>Output tokens</span><strong>{formatTokens(summary.totals.outputTokens)}</strong><small>{formatTokens(summary.totals.reasoningTokens)} reasoning</small></article>
        </section>
        <section className="usage-splits">
          <article className="usage-panel"><div className="usage-panel-heading"><h2>Routing</h2><span>Router · fallback · query rewrite</span></div><strong>{formatTokens(summary.routing.inputTokens + summary.routing.outputTokens)} tokens</strong><p>{formatUsd(summary.routing.estimatedUsd)} estimated · {formatTokens(summary.routing.calls)} calls</p></article>
          <article className="usage-panel"><div className="usage-panel-heading"><h2>Generation</h2><span>Answers · grading · quizzes · repairs</span></div><strong>{formatTokens(summary.generation.inputTokens + summary.generation.outputTokens)} tokens</strong><p>{formatUsd(summary.generation.estimatedUsd)} estimated · {formatTokens(summary.generation.calls)} calls</p></article>
        </section>
        <section className="usage-panel usage-breakdowns">
          <div><h2>By stage</h2><div className="usage-table-wrap"><table><thead><tr><th>Stage</th><th>Calls</th><th>Input</th><th>Output</th><th>Est. USD</th></tr></thead><tbody>
            {summary.stageBreakdown.length ? summary.stageBreakdown.map((row) => <tr key={row.stage}><td>{row.stage.replace(/_/g, " ")}</td><td>{formatTokens(row.calls)}</td><td>{formatTokens(row.inputTokens)}</td><td>{formatTokens(row.outputTokens)}</td><td>{formatUsd(row.estimatedUsd)}</td></tr>) : <tr><td colSpan={5}>No usage recorded yet.</td></tr>}
          </tbody></table></div></div>
          <div><h2>By model</h2><div className="usage-models">{summary.modelBreakdown.length ? summary.modelBreakdown.map((row) => <div key={`${row.provider}:${row.model}:${row.pricingVersion ?? "unknown"}`}><strong>{row.model}</strong><span>{row.provider} · {formatTokens(row.calls)} calls · {formatUsd(row.estimatedUsd)} estimated</span></div>) : <p>No model usage recorded yet.</p>}</div></div>
        </section>
        <section className="usage-panel usage-rooms"><h2>Rooms</h2><div className="usage-table-wrap"><table><thead><tr><th>Room</th><th>Calls</th><th>Input</th><th>Output</th><th>Cached</th><th>Est. USD</th></tr></thead><tbody>
          {rooms.length ? rooms.map((room) => <tr key={room.roomId}><td>{room.roomName}</td><td>{formatTokens(room.calls)}</td><td>{formatTokens(room.inputTokens)}</td><td>{formatTokens(room.outputTokens)}</td><td>{formatTokens(room.cachedTokens)}</td><td>{formatUsd(room.estimatedUsd)}</td></tr>) : <tr><td colSpan={6}>No room usage recorded yet.</td></tr>}
        </tbody></table></div></section>
        <p className="usage-estimate-note">USD figures are estimates based on the configured model price version. Provider-billed totals may differ.</p>
      </>}
    </main>
  );
}
