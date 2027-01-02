import { CitationItem, FeedbackSummary, FriendlyApiError, QueryResultPayload } from "./types";

export const API_BASE_URL = (
  process.env.NEXT_PUBLIC_API_URL || "http://localhost:8000"
).replace(/\/+$/, "");

const DEMO_API_KEY = (process.env.NEXT_PUBLIC_DEMO_API_KEY || "").trim();

function buildHeaders(extra?: Record<string, string>): Record<string, string> {
  const headers: Record<string, string> = { ...(extra || {}) };
  if (DEMO_API_KEY && !headers["X-API-Key"] && !headers["Authorization"]) {
    headers["X-API-Key"] = DEMO_API_KEY;
  }
  return headers;
}

export class ClinicalApiError extends Error {
  public readonly info: FriendlyApiError;

  constructor(info: FriendlyApiError) {
    super(info.message);
    this.info = info;
  }
}

async function parseErrorResponse(res: Response): Promise<FriendlyApiError> {
  let detailObj: Record<string, unknown> = {};
  try {
    const body = await res.json();
    if (body && typeof body === "object") {
      detailObj =
        body.detail && typeof body.detail === "object"
          ? (body.detail as Record<string, unknown>)
          : (body as Record<string, unknown>);
    }
  } catch {
    // Non-JSON response body
  }

  const code = String(detailObj.error || "");
  if (res.status === 429) {
    return {
      kind: "rate_limit",
      statusCode: 429,
      title: "Taking a brief breather",
      message:
        "You have sent several quick questions in a row. Please wait a few seconds before trying again.",
      actionLabel: "Retry Question",
    };
  }
  if (res.status === 403 && (code === "TENANT_SCOPE_FORBIDDEN" || code.includes("SCOPE"))) {
    return {
      kind: "scope_block",
      statusCode: 403,
      title: "Outside selected record scope",
      message:
        "That question references a different patient record than the one currently selected.",
      actionLabel: "Switch to All Demo Records",
    };
  }
  if (res.status === 409 || code === "HITL_APPROVAL_REQUIRED") {
    return {
      kind: "hitl_confirm",
      statusCode: 409,
      title: "Confirmation needed before replacing index",
      message:
        "Resetting the search library replaces previously uploaded notes. Confirm below if you want to proceed.",
      actionLabel: "Confirm & Load Sample Library",
    };
  }
  if (res.status === 503) {
    return {
      kind: "empty_index",
      statusCode: 503,
      title: "Search engine is warming up or library is empty",
      message:
        "The backend is either waking up from free-tier sleep or needs the sample medical documents loaded.",
      actionLabel: "Load Sample Records",
    };
  }
  if (res.status === 401 || res.status === 403) {
    return {
      kind: "generic",
      statusCode: res.status,
      title: "Access authorization required",
      message:
        String(detailObj.message || "") ||
        "This backend requires a valid demo API key or clinician approval before completing this action.",
    };
  }
  return {
    kind: "generic",
    statusCode: res.status,
    title: "Could not complete request",
    message:
      String(detailObj.message || "") ||
      `The server returned status ${res.status}. Please try again shortly.`,
  };
}

async function fetchWithColdStartHandling(
  url: string,
  init: RequestInit,
  timeoutMs = 35000
): Promise<Response> {
  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), timeoutMs);
  try {
    const res = await fetch(url, { ...init, signal: controller.signal });
    return res;
  } catch (err) {
    const isAbort = err instanceof Error && err.name === "AbortError";
    throw new ClinicalApiError({
      kind: "cold_start",
      statusCode: 0,
      title: isAbort
        ? "Backend is still waking up"
        : "Connecting to clinical backend...",
      message: isAbort
        ? "Free-tier backends (Render / HF Spaces) can take 20–40 seconds on cold start. Click Retry to reconnect."
        : `Unable to reach ${API_BASE_URL}. If the server just started or is waking up, wait a moment and click Reconnect.`,
      actionLabel: "Reconnect Engine",
    });
  } finally {
    clearTimeout(timer);
  }
}

export async function checkBackendReadiness(): Promise<{
  ready: boolean;
  indexedChunks: number;
  warmingUp: boolean;
  message: string;
}> {
  try {
    const res = await fetchWithColdStartHandling(
      `${API_BASE_URL}/health/ready`,
      { method: "GET", headers: buildHeaders() },
      12000
    );
    if (res.ok) {
      const data = await res.json();
      const chunks = Number(data?.checks?.vector_store?.indexed_chunks || 0);
      return {
        ready: Boolean(data?.ready),
        indexedChunks: chunks,
        warmingUp: false,
        message: "Connected & Ready",
      };
    }
    if (res.status === 503) {
      return {
        ready: false,
        indexedChunks: 0,
        warmingUp: false,
        message: "Connected — sample library needs loading",
      };
    }
    return {
      ready: false,
      indexedChunks: 0,
      warmingUp: false,
      message: `Backend status ${res.status}`,
    };
  } catch {
    return {
      ready: false,
      indexedChunks: 0,
      warmingUp: true,
      message: "Backend offline or waking up (cold start)",
    };
  }
}

export interface StreamHandlers {
  onMetadata?: (meta: {
    trace_id?: string;
    cache_hit?: boolean;
    chunks_count?: number;
    citations?: CitationItem[];
    blocked?: boolean;
    risk_category?: string;
  }) => void;
  onToken?: (delta: string) => void;
  onDone?: (done: {
    trace_id?: string;
    status?: string;
    ttft_ms?: number;
    tokens_per_sec?: number;
    total_ms?: number;
  }) => void;
}

export async function streamClinicalQuery(
  payload: {
    query: string;
    mode: string;
    use_rewriter: boolean;
    use_reranker: boolean;
    min_relevance_threshold?: number;
    multi_agent_rag?: boolean;
    parallel_graph?: boolean;
    require_human_review?: boolean;
    thread_id: string;
    authorized_patient_ids?: string[] | null;
    top_k?: number;
    use_cache?: boolean;
  },
  handlers: StreamHandlers,
  signal: AbortSignal
): Promise<{ receivedAnyToken: boolean }> {
  let res: Response;
  try {
    res = await fetch(`${API_BASE_URL}/query/stream`, {
      method: "POST",
      headers: buildHeaders({
        "Content-Type": "application/json",
        Accept: "text/event-stream",
      }),
      body: JSON.stringify(payload),
      signal,
    });
  } catch (err) {
    if (err instanceof Error && err.name === "AbortError") {
      throw err;
    }
    throw new ClinicalApiError({
      kind: "cold_start",
      statusCode: 0,
      title: "Connecting to clinical backend...",
      message: `Unable to reach ${API_BASE_URL}. If the server just started or is waking up, wait a moment and click Reconnect.`,
      actionLabel: "Reconnect Engine",
    });
  }

  if (!res.ok) {
    throw new ClinicalApiError(await parseErrorResponse(res));
  }

  if (!res.body) {
    throw new Error("Streaming body unavailable");
  }

  const reader = res.body.getReader();
  const decoder = new TextDecoder("utf-8");
  let buffer = "";
  let receivedAnyToken = false;

  const processFrame = (rawFrame: string) => {
    const normalized = rawFrame.replace(/\r\n/g, "\n").trim();
    if (!normalized) return;

    let eventName = "message";
    const dataLines: string[] = [];

    for (const line of normalized.split("\n")) {
      if (line.startsWith("event:")) {
        eventName = line.slice(6).trim();
      } else if (line.startsWith("data:")) {
        dataLines.push(line.slice(5).trim());
      }
    }

    if (dataLines.length === 0) return;
    const rawData = dataLines.join("\n");
    let parsed: Record<string, unknown> = {};
    try {
      parsed = JSON.parse(rawData) as Record<string, unknown>;
    } catch {
      parsed = { delta: rawData };
    }

    if (eventName === "metadata") {
      handlers.onMetadata?.({
        trace_id: typeof parsed.trace_id === "string" ? parsed.trace_id : undefined,
        cache_hit: Boolean(parsed.cache_hit),
        chunks_count: typeof parsed.chunks_count === "number" ? parsed.chunks_count : undefined,
        citations: Array.isArray(parsed.citations) ? (parsed.citations as CitationItem[]) : [],
        blocked: Boolean(parsed.blocked),
        risk_category: typeof parsed.risk_category === "string" ? parsed.risk_category : undefined,
      });
    } else if (eventName === "token") {
      const delta = typeof parsed.delta === "string" ? parsed.delta : "";
      if (delta) {
        receivedAnyToken = true;
        handlers.onToken?.(delta);
      }
    } else if (eventName === "done") {
      handlers.onDone?.({
        trace_id: typeof parsed.trace_id === "string" ? parsed.trace_id : undefined,
        status: typeof parsed.status === "string" ? parsed.status : "ok",
        ttft_ms: typeof parsed.ttft_ms === "number" ? parsed.ttft_ms : undefined,
        tokens_per_sec: typeof parsed.tokens_per_sec === "number" ? parsed.tokens_per_sec : undefined,
        total_ms: typeof parsed.total_ms === "number" ? parsed.total_ms : undefined,
      });
    } else if (eventName === "error") {
      throw new Error(String(parsed.error || "Stream generation failed"));
    }
  };

  while (true) {
    const { done, value } = await reader.read();
    if (done) {
      if (buffer.trim()) {
        processFrame(buffer);
      }
      break;
    }
    buffer += decoder.decode(value, { stream: true });
    buffer = buffer.replace(/\r\n/g, "\n");

    let splitIdx = buffer.indexOf("\n\n");
    while (splitIdx !== -1) {
      const frame = buffer.slice(0, splitIdx);
      buffer = buffer.slice(splitIdx + 2);
      processFrame(frame);
      splitIdx = buffer.indexOf("\n\n");
    }
  }

  return { receivedAnyToken };
}

export async function runClinicalQuery(payload: {
  query: string;
  mode: string;
  use_rewriter: boolean;
  use_reranker: boolean;
  min_relevance_threshold?: number;
  multi_agent_rag: boolean;
  parallel_graph: boolean;
  require_human_review?: boolean;
  thread_id: string;
  authorized_patient_ids?: string[] | null;
  top_k?: number;
  use_cache?: boolean;
}): Promise<QueryResultPayload> {
  const res = await fetchWithColdStartHandling(`${API_BASE_URL}/query`, {
    method: "POST",
    headers: buildHeaders({ "Content-Type": "application/json" }),
    body: JSON.stringify(payload),
  });
  if (!res.ok) {
    throw new ClinicalApiError(await parseErrorResponse(res));
  }
  return (await res.json()) as QueryResultPayload;
}

export async function submitHumanReview(payload: {
  thread_id: string;
  decision: "approved" | "rejected";
  reviewer?: string;
  notes?: string;
}): Promise<{ approval_status: string; reviewed_summary: string; final_answer?: string }> {
  const res = await fetchWithColdStartHandling(`${API_BASE_URL}/review`, {
    method: "POST",
    headers: buildHeaders({ "Content-Type": "application/json" }),
    body: JSON.stringify(payload),
  });
  if (!res.ok) {
    throw new ClinicalApiError(await parseErrorResponse(res));
  }
  return await res.json();
}

export async function exportApprovedReport(payload: {
  thread_id: string;
  format?: "json" | "text";
}): Promise<{
  status: string;
  thread_id: string;
  approval_status: string;
  reviewed_summary: string;
  disclaimer?: string;
}> {
  const res = await fetchWithColdStartHandling(`${API_BASE_URL}/export/report`, {
    method: "POST",
    headers: buildHeaders({ "Content-Type": "application/json" }),
    body: JSON.stringify({ thread_id: payload.thread_id, format: payload.format || "json" }),
  });
  if (!res.ok) {
    throw new ClinicalApiError(await parseErrorResponse(res));
  }
  return await res.json();
}

export async function uploadClinicalFile(file: File): Promise<{
  status: string;
  filename: string;
  chunks_added: number;
  chunks_submitted?: number;
  indexed_chunks: number;
}> {
  const form = new FormData();
  form.append("file", file);
  form.append("chunking_strategy", "fixed");
  const res = await fetchWithColdStartHandling(`${API_BASE_URL}/ingest/upload`, {
    method: "POST",
    headers: buildHeaders(),
    body: form,
  });
  if (!res.ok) {
    throw new ClinicalApiError(await parseErrorResponse(res));
  }
  return await res.json();
}

export async function bootstrapSampleCorpus(confirmDestructive = false): Promise<{
  total_chunks: number;
}> {
  const res = await fetchWithColdStartHandling(`${API_BASE_URL}/ingest`, {
    method: "POST",
    headers: buildHeaders({
      "Content-Type": "application/json",
      ...(confirmDestructive ? { "X-HITL-Approved": "true" } : {}),
    }),
    body: JSON.stringify({
      chunking_strategy: "fixed",
      reset_index: true,
      confirm_destructive: confirmDestructive,
    }),
  });
  if (!res.ok) {
    throw new ClinicalApiError(await parseErrorResponse(res));
  }
  return await res.json();
}

export async function sendAnonymizedFeedback(payload: {
  helpful: boolean;
  view_mode: string;
  retrieval_mode: string;
  mode_used: string;
  latency_ms: number;
  comment?: string;
  session_id?: string;
}): Promise<{ summary: FeedbackSummary }> {
  const res = await fetchWithColdStartHandling(
    `${API_BASE_URL}/feedback`,
    {
      method: "POST",
      headers: buildHeaders({ "Content-Type": "application/json" }),
      body: JSON.stringify(payload),
    },
    10000
  );
  if (!res.ok) {
    throw new ClinicalApiError(await parseErrorResponse(res));
  }
  return await res.json();
}

export async function fetchFeedbackSummary(): Promise<FeedbackSummary | null> {
  try {
    const res = await fetch(`${API_BASE_URL}/feedback/summary`, {
      headers: buildHeaders(),
    });
    if (!res.ok) return null;
    return (await res.json()) as FeedbackSummary;
  } catch {
    return null;
  }
}
