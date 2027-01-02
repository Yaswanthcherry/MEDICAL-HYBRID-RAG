import { API_BASE_URL } from "./api";

const SESSION_STORAGE_KEY = "medclarity_anon_sid";

export interface AdminAnalyticsEventRow {
  event_id: string;
  timestamp: string;
  event_type: "page_view" | "query_submitted" | "sample_click" | "upload_completed" | "feedback";
  session_id: string;
  tab?: string;
  retrieval_mode?: string;
  mode_used?: string;
  view_mode?: string;
  latency_ms?: number;
  ttft_ms?: number;
  abstained?: boolean;
  sample_target?: string;
  file_type?: string;
  chunks_added?: number;
  rating?: string;
}

export interface AdminAnalyticsPayload {
  total_unique_sessions: number;
  total_events: number;
  total_queries: number;
  abstained_queries: number;
  total_uploads: number;
  total_feedback: number;
  helpful_count: number;
  not_helpful_count: number;
  helpfulness_pct: number;
  median_latency_ms: number;
  avg_ttft_ms: number;
  retrieval_mode_usage: Record<string, number>;
  executed_mode_usage: Record<string, number>;
  sample_clicks: Record<string, number>;
  tab_views: Record<string, number>;
  recent_events: AdminAnalyticsEventRow[];
}

export function getAnonymousSessionId(): string {
  if (typeof window === "undefined") return "ssr";
  try {
    const existing = window.localStorage.getItem(SESSION_STORAGE_KEY);
    if (existing && /^[a-zA-Z0-9_-]{8,48}$/.test(existing)) {
      return existing;
    }
    const fresh =
      typeof window.crypto?.randomUUID === "function"
        ? window.crypto.randomUUID()
        : `sid-${Date.now().toString(36)}-${Math.random().toString(36).slice(2, 10)}`;
    window.localStorage.setItem(SESSION_STORAGE_KEY, fresh);
    return fresh;
  } catch {
    return "anon-browser";
  }
}

export function trackUiEvent(payload: {
  event_type: "page_view" | "query_submitted" | "sample_click" | "upload_completed" | "feedback";
  tab?: "home" | "chat" | "about";
  retrieval_mode?: string;
  mode_used?: string;
  view_mode?: string;
  latency_ms?: number;
  ttft_ms?: number;
  abstained?: boolean;
  sample_target?: string;
  file_type?: string;
  chunks_added?: number;
  rating?: "helpful" | "not_helpful";
}): void {
  if (typeof window === "undefined") return;
  try {
    const body = JSON.stringify({
      ...payload,
      session_id: getAnonymousSessionId(),
    });
    void fetch(`${API_BASE_URL}/events`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body,
      keepalive: true,
    }).catch(() => {
      // Never disturb clinical UX when offline
    });
  } catch {
    // Silent no-op
  }
}

export async function fetchAdminAnalytics(adminKey: string): Promise<AdminAnalyticsPayload> {
  const demoKey = (process.env.NEXT_PUBLIC_DEMO_API_KEY || "").trim();
  const headers: Record<string, string> = {
    "X-Admin-Key": adminKey.trim(),
  };
  if (demoKey) {
    headers["X-API-Key"] = demoKey;
  }

  const res = await fetch(`${API_BASE_URL}/admin/analytics?limit=100`, {
    method: "GET",
    headers,
    cache: "no-store",
  });

  if (!res.ok) {
    let msg = `Authentication failed (${res.status})`;
    try {
      const errBody = await res.json();
      const detail = errBody?.detail;
      if (detail?.message) msg = String(detail.message);
      else if (typeof detail === "string") msg = detail;
    } catch {
      // ignore parse failure
    }
    throw new Error(msg);
  }

  return (await res.json()) as AdminAnalyticsPayload;
}
