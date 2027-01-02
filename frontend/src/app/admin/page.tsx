"use client";

import React, { useCallback, useEffect, useState } from "react";
import {
  Activity,
  BarChart3,
  Clock,
  Download,
  FileSpreadsheet,
  HeartPulse,
  Lock,
  LogOut,
  MousePointerClick,
  RefreshCw,
  ShieldCheck,
  ThumbsUp,
  Upload,
  Users,
} from "lucide-react";
import { AdminAnalyticsPayload, fetchAdminAnalytics } from "@/lib/analytics";

const ADMIN_SESSION_KEY = "medclarity_admin_key";

const MODE_LABELS: Record<string, string> = {
  auto: "Auto (Smart Select)",
  fast: "Fast Lookup",
  deep_dive: "Clinical Deep Dive",
  evidence_checked: "Evidence-Checked",
};

const EVENT_BADGES: Record<string, string> = {
  page_view: "bg-slate-100 text-slate-700 border-slate-200",
  query_submitted: "bg-blue-50 text-blue-700 border-blue-200",
  sample_click: "bg-sky-50 text-sky-700 border-sky-200",
  upload_completed: "bg-emerald-50 text-emerald-700 border-emerald-200",
  feedback: "bg-amber-50 text-amber-800 border-amber-200",
};

function formatEventDetail(ev: AdminAnalyticsPayload["recent_events"][number]): string {
  if (ev.event_type === "page_view") {
    return `Viewed tab: ${ev.tab || "home"}`;
  }
  if (ev.event_type === "query_submitted") {
    return `${MODE_LABELS[ev.mode_used || "fast"] || ev.mode_used} · ${Math.round(
      ev.latency_ms || 0
    )} ms${ev.abstained ? " · abstained" : ""}`;
  }
  if (ev.event_type === "sample_click") {
    return `Clicked sample: ${ev.sample_target || "record"}`;
  }
  if (ev.event_type === "upload_completed") {
    return `Uploaded ${ev.file_type || ".txt"} (+${ev.chunks_added ?? 0} chunks)`;
  }
  if (ev.event_type === "feedback") {
    return `Rated ${ev.rating === "helpful" ? "Helpful" : "Not Helpful"} (${ev.view_mode || "patient"})`;
  }
  return ev.event_type;
}

export default function AdminAnalyticsPage() {
  const [passcodeInput, setPasscodeInput] = useState("");
  const [adminKey, setAdminKey] = useState<string | null>(null);
  const [data, setData] = useState<AdminAnalyticsPayload | null>(null);
  const [loading, setLoading] = useState(false);
  const [authError, setAuthError] = useState<string | null>(null);

  const loadAnalytics = useCallback(async (keyToUse: string, persist = false) => {
    setLoading(true);
    setAuthError(null);
    try {
      const payload = await fetchAdminAnalytics(keyToUse);
      setData(payload);
      setAdminKey(keyToUse);
      if (persist && typeof window !== "undefined") {
        window.sessionStorage.setItem(ADMIN_SESSION_KEY, keyToUse);
      }
    } catch (err) {
      setData(null);
      setAdminKey(null);
      if (typeof window !== "undefined") {
        window.sessionStorage.removeItem(ADMIN_SESSION_KEY);
      }
      setAuthError(err instanceof Error ? err.message : "Invalid admin passcode.");
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    if (typeof window === "undefined") return;
    const saved = window.sessionStorage.getItem(ADMIN_SESSION_KEY);
    if (saved) {
      void loadAnalytics(saved, false);
    }
  }, [loadAnalytics]);

  function handleSignOut() {
    setAdminKey(null);
    setData(null);
    setPasscodeInput("");
    setAuthError(null);
    if (typeof window !== "undefined") {
      window.sessionStorage.removeItem(ADMIN_SESSION_KEY);
    }
  }

  function handleExportJson() {
    if (!data) return;
    const blob = new Blob([JSON.stringify(data, null, 2)], { type: "application/json" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = `medclarity-analytics-${new Date().toISOString().slice(0, 10)}.json`;
    a.click();
    URL.revokeObjectURL(url);
  }

  function handleExportCsv() {
    if (!data) return;
    const cols = [
      "timestamp",
      "event_type",
      "session_id",
      "tab",
      "retrieval_mode",
      "mode_used",
      "view_mode",
      "latency_ms",
      "ttft_ms",
      "abstained",
      "sample_target",
      "file_type",
      "chunks_added",
      "rating",
    ];
    const escapeCell = (val: unknown) => {
      const s = val === undefined || val === null ? "" : String(val);
      return `"${s.replace(/"/g, '""')}"`;
    };
    const lines = [
      cols.join(","),
      ...data.recent_events.map((ev) =>
        cols.map((c) => escapeCell(ev[c as keyof typeof ev])).join(",")
      ),
    ];
    const blob = new Blob([lines.join("\n")], { type: "text/csv;charset=utf-8" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = `medclarity-events-${new Date().toISOString().slice(0, 10)}.csv`;
    a.click();
    URL.revokeObjectURL(url);
  }

  // Passcode Gate Screen
  if (!adminKey || !data) {
    return (
      <div className="flex min-h-screen items-center justify-center bg-[#F4F7FB] px-4">
        <div className="w-full max-w-md rounded-3xl border border-slate-200 bg-white p-8 shadow-card">
          <div className="flex items-center gap-3">
            <div className="flex h-10 w-10 items-center justify-center rounded-2xl bg-blue-600 text-white shadow-sm">
              <Lock className="h-5 w-5" />
            </div>
            <div>
              <h1 className="text-lg font-bold text-slate-900">Developer Analytics</h1>
              <p className="text-xs text-slate-500">Protected by X-Admin-Key · Zero PHI stored</p>
            </div>
          </div>

          <form
            onSubmit={(e) => {
              e.preventDefault();
              if (passcodeInput.trim()) {
                void loadAnalytics(passcodeInput.trim(), true);
              }
            }}
            className="mt-6 space-y-4"
          >
            <div>
              <label
                htmlFor="admin-passcode"
                className="block text-xs font-semibold text-slate-700"
              >
                Admin Passcode (`ADMIN_DASHBOARD_KEY`)
              </label>
              <input
                id="admin-passcode"
                type="password"
                value={passcodeInput}
                onChange={(e) => setPasscodeInput(e.target.value)}
                placeholder="Enter backend ADMIN_DASHBOARD_KEY..."
                className="mt-1.5 w-full rounded-2xl border border-slate-200 bg-slate-50 px-4 py-2.5 text-sm text-slate-900 focus:border-blue-500 focus:bg-white focus:outline-none"
                autoFocus
              />
            </div>

            {authError && (
              <div className="rounded-2xl border border-rose-200 bg-rose-50 px-3.5 py-2.5 text-xs font-medium text-rose-700">
                {authError}
              </div>
            )}

            <button
              type="submit"
              disabled={loading || !passcodeInput.trim()}
              className="w-full rounded-full bg-blue-600 py-2.5 text-xs font-bold text-white shadow-sm transition hover:bg-blue-700 disabled:opacity-50"
            >
              {loading ? "Verifying..." : "Unlock Analytics Dashboard"}
            </button>
          </form>
        </div>
      </div>
    );
  }

  const modeTotal = Math.max(
    1,
    Object.values(data.retrieval_mode_usage || {}).reduce((a, b) => a + b, 0)
  );
  const sampleEntries = Object.entries(data.sample_clicks || {});
  const tabEntries = Object.entries(data.tab_views || {});

  return (
    <div className="min-h-screen bg-[#F4F7FB] text-slate-900">
      {/* Admin Header */}
      <header className="sticky top-0 z-20 border-b border-slate-200 bg-white/90 backdrop-blur-md">
        <div className="mx-auto flex max-w-6xl flex-wrap items-center justify-between gap-3 px-4 py-3.5 sm:px-6">
          <div className="flex items-center gap-2.5">
            <div className="flex h-9 w-9 items-center justify-center rounded-xl bg-blue-600 text-white">
              <HeartPulse className="h-5 w-5" />
            </div>
            <div>
              <h1 className="text-sm font-bold text-slate-900 sm:text-base">
                MedClarity · Developer Analytics
              </h1>
              <p className="text-[11px] text-slate-500">
                Anonymized usage telemetry (UUID session_id · zero PHI/prompts)
              </p>
            </div>
          </div>

          <div className="flex flex-wrap items-center gap-2">
            <button
              type="button"
              onClick={() => void loadAnalytics(adminKey, false)}
              disabled={loading}
              className="inline-flex items-center gap-1.5 rounded-full border border-slate-200 bg-white px-3.5 py-1.5 text-xs font-semibold text-slate-700 transition hover:bg-slate-50"
            >
              <RefreshCw className={`h-3.5 w-3.5 ${loading ? "animate-spin" : ""}`} />
              Refresh
            </button>
            <button
              type="button"
              onClick={handleExportJson}
              className="inline-flex items-center gap-1.5 rounded-full border border-blue-200 bg-blue-50 px-3.5 py-1.5 text-xs font-semibold text-blue-700 transition hover:bg-blue-100"
            >
              <Download className="h-3.5 w-3.5" />
              Export JSON
            </button>
            <button
              type="button"
              onClick={handleExportCsv}
              className="inline-flex items-center gap-1.5 rounded-full border border-slate-200 bg-white px-3.5 py-1.5 text-xs font-semibold text-slate-700 transition hover:bg-slate-50"
            >
              <FileSpreadsheet className="h-3.5 w-3.5" />
              Export CSV
            </button>
            <button
              type="button"
              onClick={handleSignOut}
              className="inline-flex items-center gap-1.5 rounded-full border border-rose-200 bg-rose-50 px-3.5 py-1.5 text-xs font-semibold text-rose-700 transition hover:bg-rose-100"
            >
              <LogOut className="h-3.5 w-3.5" />
              Lock
            </button>
          </div>
        </div>
      </header>

      <main className="mx-auto max-w-6xl space-y-6 px-4 py-6 sm:px-6">
        {/* 5 KPI Cards */}
        <section className="grid gap-4 sm:grid-cols-2 lg:grid-cols-5">
          <KpiCard
            icon={Users}
            label="Unique Sessions"
            value={String(data.total_unique_sessions)}
            sub={`${data.total_events} total events`}
            tone="text-blue-600 bg-blue-50"
          />
          <KpiCard
            icon={BarChart3}
            label="Total Queries"
            value={String(data.total_queries)}
            sub={`${data.abstained_queries} honest abstentions`}
            tone="text-sky-600 bg-sky-50"
          />
          <KpiCard
            icon={ThumbsUp}
            label="Helpful Rating"
            value={`${data.helpfulness_pct}%`}
            sub={`${data.helpful_count} helpful / ${data.not_helpful_count} not`}
            tone="text-emerald-600 bg-emerald-50"
          />
          <KpiCard
            icon={Clock}
            label="Median Latency"
            value={`${Math.round(data.median_latency_ms)} ms`}
            sub={`Avg TTFT: ${Math.round(data.avg_ttft_ms)} ms`}
            tone="text-amber-600 bg-amber-50"
          />
          <KpiCard
            icon={Upload}
            label="Total Uploads"
            value={String(data.total_uploads)}
            sub="PDF / TXT / MD / DOCX"
            tone="text-slate-700 bg-slate-100"
          />
        </section>

        {/* Breakdown Row: Modes + Samples & Tabs */}
        <section className="grid gap-5 lg:grid-cols-12">
          {/* Retrieval Mode Usage */}
          <div className="rounded-3xl border border-slate-200 bg-white p-6 shadow-card lg:col-span-6">
            <div className="mb-4 flex items-center gap-2">
              <Activity className="h-4 w-4 text-blue-600" />
              <h2 className="text-sm font-bold text-slate-900">Retrieval Mode Usage Breakdown</h2>
            </div>
            <div className="space-y-3">
              {Object.entries(data.retrieval_mode_usage || {}).map(([modeId, count]) => {
                const pct = Math.round((count / modeTotal) * 100);
                return (
                  <div key={modeId} className="space-y-1">
                    <div className="flex items-center justify-between text-xs">
                      <span className="font-semibold text-slate-700">
                        {MODE_LABELS[modeId] || modeId}
                      </span>
                      <span className="text-slate-500">
                        {count} queries ({data.total_queries > 0 ? pct : 0}%)
                      </span>
                    </div>
                    <div className="h-2.5 w-full overflow-hidden rounded-full bg-slate-100">
                      <div
                        className="h-full rounded-full bg-blue-600 transition-all"
                        style={{ width: `${data.total_queries > 0 ? pct : 0}%` }}
                      />
                    </div>
                  </div>
                );
              })}
            </div>
          </div>

          {/* Most Clicked Sample Cases & Page Views */}
          <div className="rounded-3xl border border-slate-200 bg-white p-6 shadow-card lg:col-span-6">
            <div className="mb-4 flex items-center gap-2">
              <MousePointerClick className="h-4 w-4 text-blue-600" />
              <h2 className="text-sm font-bold text-slate-900">
                Most Clicked Sample Cases & Tabs
              </h2>
            </div>

            <div className="grid gap-4 sm:grid-cols-2">
              <div>
                <p className="mb-2 text-[11px] font-semibold uppercase tracking-wider text-slate-400">
                  Sample Clicks
                </p>
                {sampleEntries.length === 0 ? (
                  <p className="text-xs text-slate-500">No sample clicks recorded yet.</p>
                ) : (
                  <div className="space-y-2">
                    {sampleEntries.map(([name, cnt]) => (
                      <div
                        key={name}
                        className="flex items-center justify-between rounded-2xl border border-slate-100 bg-slate-50 px-3 py-2 text-xs"
                      >
                        <span className="font-semibold text-slate-800">{name}</span>
                        <span className="rounded-full bg-white px-2 py-0.5 font-bold text-blue-700 ring-1 ring-slate-200">
                          {cnt}
                        </span>
                      </div>
                    ))}
                  </div>
                )}
              </div>

              <div>
                <p className="mb-2 text-[11px] font-semibold uppercase tracking-wider text-slate-400">
                  Page / Tab Views
                </p>
                <div className="space-y-2">
                  {tabEntries.map(([tab, cnt]) => (
                    <div
                      key={tab}
                      className="flex items-center justify-between rounded-2xl border border-slate-100 bg-slate-50 px-3 py-2 text-xs"
                    >
                      <span className="font-semibold capitalize text-slate-800">{tab}</span>
                      <span className="rounded-full bg-white px-2 py-0.5 font-bold text-slate-700 ring-1 ring-slate-200">
                        {cnt}
                      </span>
                    </div>
                  ))}
                </div>
              </div>
            </div>
          </div>
        </section>

        {/* Recent Anonymous Activity Feed */}
        <section className="rounded-3xl border border-slate-200 bg-white p-6 shadow-card">
          <div className="mb-4 flex flex-wrap items-center justify-between gap-2">
            <div className="flex items-center gap-2">
              <ShieldCheck className="h-4 w-4 text-emerald-600" />
              <h2 className="text-sm font-bold text-slate-900">Recent Anonymous Activity Feed</h2>
            </div>
            <span className="text-[11px] text-slate-400">
              Latest {data.recent_events.length} events · Zero PHI or raw prompts stored
            </span>
          </div>

          {data.recent_events.length === 0 ? (
            <p className="text-xs text-slate-500">No anonymous events recorded yet.</p>
          ) : (
            <div className="overflow-x-auto">
              <table className="w-full border-collapse text-left text-xs">
                <thead>
                  <tr className="border-b border-slate-200 text-[11px] uppercase tracking-wide text-slate-400">
                    <th className="py-2 pr-4">Time (UTC)</th>
                    <th className="py-2 pr-4">Event</th>
                    <th className="py-2 pr-4">Session</th>
                    <th className="py-2">Summary</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-100">
                  {data.recent_events.map((ev) => (
                    <tr key={ev.event_id} className="hover:bg-slate-50">
                      <td className="whitespace-nowrap py-2.5 pr-4 font-mono text-[11px] text-slate-500">
                        {ev.timestamp.replace("T", " ").replace("Z", "")}
                      </td>
                      <td className="py-2.5 pr-4">
                        <span
                          className={`inline-flex rounded-full border px-2.5 py-0.5 text-[10px] font-semibold ${
                            EVENT_BADGES[ev.event_type] || "bg-slate-100 text-slate-700"
                          }`}
                        >
                          {ev.event_type}
                        </span>
                      </td>
                      <td className="whitespace-nowrap py-2.5 pr-4 font-mono text-[11px] text-slate-500">
                        {ev.session_id.slice(0, 12)}
                      </td>
                      <td className="py-2.5 text-slate-700">{formatEventDetail(ev)}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}
        </section>
      </main>
    </div>
  );
}

function KpiCard({
  icon: Icon,
  label,
  value,
  sub,
  tone,
}: {
  icon: React.ComponentType<{ className?: string }>;
  label: string;
  value: string;
  sub: string;
  tone: string;
}) {
  return (
    <div className="rounded-3xl border border-slate-200 bg-white p-5 shadow-card">
      <div className="flex items-center justify-between">
        <span className="text-xs font-semibold text-slate-500">{label}</span>
        <div className={`flex h-8 w-8 items-center justify-center rounded-xl ${tone}`}>
          <Icon className="h-4 w-4" />
        </div>
      </div>
      <p className="mt-2.5 text-2xl font-bold tracking-tight text-slate-900">{value}</p>
      <p className="mt-0.5 text-[11px] text-slate-500">{sub}</p>
    </div>
  );
}
