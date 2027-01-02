"use client";

import React, { useEffect, useRef, useState } from "react";
import {
  AlertCircle,
  ArrowRight,
  HeartPulse,
  HelpCircle,
  Loader2,
  RefreshCw,
  Send,
  Square,
  Stethoscope,
  User,
} from "lucide-react";
import AboutSection from "@/components/AboutSection";
import AnswerCard from "@/components/AnswerCard";
import HealthSnapshotPanel from "@/components/HealthSnapshotPanel";
import SampleSidebar from "@/components/SampleSidebar";
import {
  bootstrapSampleCorpus,
  checkBackendReadiness,
  fetchFeedbackSummary,
  runClinicalQuery,
  streamClinicalQuery,
  ClinicalApiError,
} from "@/lib/api";
import { RETRIEVAL_MODES, resolveAdaptiveMode, SAMPLE_PATIENTS } from "@/lib/modes";
import { trackUiEvent } from "@/lib/analytics";
import {
  ChatTurn,
  FeedbackSummary,
  FriendlyApiError,
  RetrievalModeId,
  ViewMode,
} from "@/lib/types";

type TopNavTab = "home" | "chat" | "about";

export default function ClinicalHomePage() {
  const [activeTab, setActiveTab] = useState<TopNavTab>("home");
  const [showHowItWorks, setShowHowItWorks] = useState(false);
  const [viewMode, setViewMode] = useState<ViewMode>("patient");
  const [selectedMode, setSelectedMode] = useState<RetrievalModeId>("auto");
  const [activePatientId, setActivePatientId] = useState<string | null>("SYN-001");
  const [uploadedFilename, setUploadedFilename] = useState<string | null>(null);
  const [queryInput, setQueryInput] = useState("");
  const [loading, setLoading] = useState(false);
  const [turns, setTurns] = useState<ChatTurn[]>([]);
  const [apiError, setApiError] = useState<FriendlyApiError | null>(null);
  const [showStatusPopover, setShowStatusPopover] = useState(false);
  const [backendStatus, setBackendStatus] = useState<{
    ready: boolean;
    indexedChunks: number;
    warmingUp: boolean;
    message: string;
  }>({
    ready: false,
    indexedChunks: 0,
    warmingUp: true,
    message: "Checking clinical engine...",
  });
  const [feedbackSummary, setFeedbackSummary] = useState<FeedbackSummary | null>(null);

  const abortControllerRef = useRef<AbortController | null>(null);
  const activeStreamIdRef = useRef<string | null>(null);

  async function refreshStatus() {
    const status = await checkBackendReadiness();
    setBackendStatus(status);
    const fb = await fetchFeedbackSummary();
    if (fb) setFeedbackSummary(fb);
  }

  useEffect(() => {
    void refreshStatus();
  }, []);

  useEffect(() => {
    trackUiEvent({ event_type: "page_view", tab: activeTab });
  }, [activeTab]);

  function handleStopStreaming() {
    if (abortControllerRef.current) {
      abortControllerRef.current.abort();
      abortControllerRef.current = null;
    }
    const sid = activeStreamIdRef.current;
    if (sid) {
      setTurns((prev) =>
        prev.map((t) =>
          t.id === sid ? { ...t, isStreaming: false, streamStage: "stopped" } : t
        )
      );
      activeStreamIdRef.current = null;
    }
    setLoading(false);
  }

  async function executeQuestion(
    rawQuestion: string,
    overridePatientScope?: string | null,
    forceHumanReview = false
  ) {
    const trimmed = rawQuestion.trim();
    if (!trimmed) return;

    if (abortControllerRef.current) {
      abortControllerRef.current.abort();
    }

    const targetScope =
      overridePatientScope !== undefined ? overridePatientScope : activePatientId;
    if (overridePatientScope !== undefined) {
      setActivePatientId(overridePatientScope);
    }

    setActiveTab("chat");

    const resolved = resolveAdaptiveMode(
      selectedMode,
      trimmed,
      targetScope,
      viewMode === "clinician" || forceHumanReview
    );

    const threadId = `ui-${Date.now()}-${Math.random().toString(36).slice(2, 7)}`;
    setLoading(true);
    setApiError(null);
    setQueryInput("");

    // HITL verification path (multi-agent + checkpoint)
    if (forceHumanReview) {
      try {
        const res = await runClinicalQuery({
          query: trimmed,
          mode: resolved.params.mode,
          use_rewriter: resolved.params.use_rewriter,
          use_reranker: resolved.params.use_reranker,
          min_relevance_threshold: resolved.params.min_relevance_threshold,
          multi_agent_rag: true,
          parallel_graph: resolved.params.parallel_graph,
          require_human_review: true,
          thread_id: threadId,
          authorized_patient_ids: targetScope ? [targetScope] : null,
          top_k: 5,
          use_cache: false,
        });

        const verifiedTurn: ChatTurn = {
          id: threadId,
          question: trimmed,
          viewMode,
          selectedMode,
          modeUsed: resolved.modeUsed,
          modeLabel: resolved.label,
          modeReason: resolved.reason,
          patientScopeId: targetScope,
          answer: res.answer,
          citations: res.citations || [],
          structuredOutput: res.structured_output || null,
          threadId: res.thread_id || threadId,
          approvalStatus: res.approval_status || "not_required",
          pendingReview: Boolean(res.pending_review),
          reviewedSummary: res.reviewed_summary || "",
          totalLatencyMs: Number(res.latency_ms?.total_ms || 0),
          isStreaming: false,
          streamStage: "complete",
          feedbackSubmitted: null,
        };
        setTurns((prev) => [verifiedTurn, ...prev]);
      } catch (err) {
        if (err instanceof ClinicalApiError) {
          setApiError(err.info);
        } else {
          setApiError({
            kind: "generic",
            statusCode: 0,
            title: "Verification did not complete",
            message: "Unable to run verification review right now. Please try again.",
          });
        }
      } finally {
        setLoading(false);
      }
      return;
    }

    // Live SSE Token Streaming via POST /query/stream
    const controller = new AbortController();
    abortControllerRef.current = controller;
    activeStreamIdRef.current = threadId;

    const streamingTurn: ChatTurn = {
      id: threadId,
      question: trimmed,
      viewMode,
      selectedMode,
      modeUsed: resolved.modeUsed,
      modeLabel: resolved.label,
      modeReason: resolved.reason,
      patientScopeId: targetScope,
      answer: "",
      citations: [],
      structuredOutput: null,
      threadId,
      approvalStatus: "not_required",
      pendingReview: false,
      reviewedSummary: "",
      totalLatencyMs: 0,
      isStreaming: true,
      streamStage: "searching",
      feedbackSubmitted: null,
    };
    setTurns((prev) => [streamingTurn, ...prev]);

    const t0 = performance.now();
    let anyTokenReceived = false;

    try {
      const { receivedAnyToken } = await streamClinicalQuery(
        {
          query: trimmed,
          mode: resolved.params.mode,
          use_rewriter: resolved.params.use_rewriter,
          use_reranker: resolved.params.use_reranker,
          min_relevance_threshold: resolved.params.min_relevance_threshold,
          thread_id: threadId,
          authorized_patient_ids: targetScope ? [targetScope] : null,
          top_k: 5,
          use_cache: true,
        },
        {
          onMetadata: (meta) => {
            setTurns((prev) =>
              prev.map((t) =>
                t.id === threadId
                  ? {
                      ...t,
                      citations: meta.citations || t.citations,
                      streamStage: "streaming",
                    }
                  : t
              )
            );
          },
          onToken: (delta) => {
            anyTokenReceived = true;
            setTurns((prev) =>
              prev.map((t) =>
                t.id === threadId
                  ? {
                      ...t,
                      answer: t.answer + delta,
                      streamStage: "streaming",
                    }
                  : t
              )
            );
          },
          onDone: (done) => {
            const finalLat =
              typeof done.total_ms === "number"
                ? done.total_ms
                : Math.round(performance.now() - t0);
            const streamAbstained = done.status === "abstain";
            trackUiEvent({
              event_type: "query_submitted",
              retrieval_mode: selectedMode,
              mode_used: resolved.modeUsed,
              view_mode: viewMode,
              latency_ms: finalLat,
              ttft_ms: done.ttft_ms || 0,
              abstained: streamAbstained,
            });
            setTurns((prev) =>
              prev.map((t) =>
                t.id === threadId
                  ? {
                      ...t,
                      isStreaming: false,
                      streamStage: "complete",
                      ttftMs: done.ttft_ms,
                      tokensPerSec: done.tokens_per_sec,
                      totalLatencyMs: finalLat,
                    }
                  : t
              )
            );
          },
        },
        controller.signal
      );

      setTurns((prev) =>
        prev.map((t) =>
          t.id === threadId && t.isStreaming
            ? {
                ...t,
                isStreaming: false,
                streamStage: receivedAnyToken ? "complete" : t.streamStage,
                totalLatencyMs: t.totalLatencyMs || Math.round(performance.now() - t0),
              }
            : t
        )
      );
    } catch (err) {
      if (err instanceof Error && err.name === "AbortError") {
        setTurns((prev) =>
          prev.map((t) =>
            t.id === threadId
              ? {
                  ...t,
                  isStreaming: false,
                  streamStage: "stopped",
                  totalLatencyMs: Math.round(performance.now() - t0),
                }
              : t
          )
        );
        return;
      }

      if (err instanceof ClinicalApiError) {
        if (!anyTokenReceived) {
          setTurns((prev) => prev.filter((t) => t.id !== threadId));
        }
        setApiError(err.info);
        return;
      }

      // Fallback to POST /query only if streaming fails unexpectedly
      try {
        const res = await runClinicalQuery({
          query: trimmed,
          mode: resolved.params.mode,
          use_rewriter: resolved.params.use_rewriter,
          use_reranker: resolved.params.use_reranker,
          min_relevance_threshold: resolved.params.min_relevance_threshold,
          multi_agent_rag: resolved.params.multi_agent_rag,
          parallel_graph: resolved.params.parallel_graph,
          require_human_review: false,
          thread_id: threadId,
          authorized_patient_ids: targetScope ? [targetScope] : null,
          top_k: 5,
          use_cache: true,
        });
        setTurns((prev) =>
          prev.map((t) =>
            t.id === threadId
              ? {
                  ...t,
                  answer: res.answer,
                  citations: res.citations || [],
                  structuredOutput: res.structured_output || null,
                  threadId: res.thread_id || threadId,
                  approvalStatus: res.approval_status || "not_required",
                  pendingReview: Boolean(res.pending_review),
                  reviewedSummary: res.reviewed_summary || "",
                  totalLatencyMs: Number(res.latency_ms?.total_ms || 0),
                  isStreaming: false,
                  streamStage: "fallback",
                }
              : t
          )
        );
      } catch (fallbackErr) {
        if (!anyTokenReceived) {
          setTurns((prev) => prev.filter((t) => t.id !== threadId));
        }
        if (fallbackErr instanceof ClinicalApiError) {
          setApiError(fallbackErr.info);
        } else {
          setApiError({
            kind: "generic",
            statusCode: 0,
            title: "Something went wrong",
            message: "Unable to complete your question right now. Please try again.",
          });
        }
      }
    } finally {
      if (abortControllerRef.current === controller) {
        abortControllerRef.current = null;
      }
      if (activeStreamIdRef.current === threadId) {
        activeStreamIdRef.current = null;
      }
      setLoading(false);
    }
  }

  async function handleErrorAction(errInfo: FriendlyApiError) {
    if (errInfo.kind === "scope_block") {
      setActivePatientId(null);
      setApiError(null);
      return;
    }
    if (errInfo.kind === "cold_start" || errInfo.kind === "rate_limit") {
      setApiError(null);
      await refreshStatus();
      return;
    }
    if (errInfo.kind === "empty_index" || errInfo.kind === "hitl_confirm") {
      setLoading(true);
      try {
        await bootstrapSampleCorpus(errInfo.kind === "hitl_confirm");
        setApiError(null);
        await refreshStatus();
      } catch (innerErr) {
        if (innerErr instanceof ClinicalApiError) {
          setApiError(innerErr.info);
        }
      } finally {
        setLoading(false);
      }
    }
  }

  function handleUpdateTurn(id: string, patch: Partial<ChatTurn>) {
    setTurns((prev) => prev.map((t) => (t.id === id ? { ...t, ...patch } : t)));
  }

  const activeModeInfo = RETRIEVAL_MODES.find((m) => m.id === selectedMode)!;

  return (
    <div className="min-h-screen bg-[#F4F7FB] text-slate-900">
      {/* SINGLE-ROW SAAS HEADER */}
      <header className="sticky top-0 z-30 border-b border-slate-200/80 bg-white/90 backdrop-blur-md">
        <div className="mx-auto flex h-16 max-w-6xl items-center justify-between gap-4 px-4 sm:px-6">
          {/* Left: Logo + MedClarity + Subtle Badge */}
          <div className="flex shrink-0 items-center gap-2.5">
            <div className="flex h-9 w-9 items-center justify-center rounded-xl bg-blue-600 text-white shadow-sm">
              <HeartPulse className="h-5 w-5" />
            </div>
            <div className="flex items-center gap-2">
              <span className="text-base font-bold tracking-tight text-slate-900">
                MedClarity
              </span>
              <span className="hidden rounded-full border border-slate-200 bg-slate-50 px-2 py-0.5 text-[10px] font-semibold text-slate-600 sm:inline-flex">
                Synthetic Demo
              </span>
            </div>
          </div>

          {/* Center: 3 Clean SaaS Pills */}
          <nav
            aria-label="Primary Navigation"
            className="inline-flex items-center gap-1 rounded-full border border-slate-200 bg-slate-100/80 p-1"
          >
            <button
              type="button"
              onClick={() => setActiveTab("home")}
              className={`rounded-full px-3.5 py-1.5 text-xs font-semibold transition sm:px-4 ${
                activeTab === "home"
                  ? "bg-white text-blue-600 shadow-sm"
                  : "text-slate-600 hover:text-slate-900"
              }`}
            >
              Home
            </button>
            <button
              type="button"
              onClick={() => setActiveTab("chat")}
              className={`inline-flex items-center gap-1.5 rounded-full px-3.5 py-1.5 text-xs font-semibold transition sm:px-4 ${
                activeTab === "chat"
                  ? "bg-white text-blue-600 shadow-sm"
                  : "text-slate-600 hover:text-slate-900"
              }`}
            >
              Hybrid RAG Chat
              {turns.length > 0 && (
                <span className="rounded-full bg-blue-100 px-1.5 py-0.5 text-[10px] font-bold text-blue-700">
                  {turns.length}
                </span>
              )}
            </button>
            <button
              type="button"
              onClick={() => setActiveTab("about")}
              className={`rounded-full px-3.5 py-1.5 text-xs font-semibold transition sm:px-4 ${
                activeTab === "about"
                  ? "bg-white text-blue-600 shadow-sm"
                  : "text-slate-600 hover:text-slate-900"
              }`}
            >
              About
            </button>
          </nav>

          {/* Right: Single Clean Status Dot Pill */}
          <div className="relative shrink-0">
            <button
              type="button"
              onClick={() => setShowStatusPopover((v) => !v)}
              className="inline-flex items-center gap-2 rounded-full border border-slate-200 bg-white px-3 py-1.5 text-xs font-semibold text-slate-700 transition hover:bg-slate-50"
              title="Backend readiness & session stats"
            >
              <span
                className={`h-2 w-2 rounded-full ${
                  backendStatus.ready
                    ? "bg-emerald-500"
                    : backendStatus.warmingUp
                    ? "animate-pulse bg-amber-500"
                    : "bg-slate-400"
                }`}
              />
              <span>{backendStatus.ready ? "Live" : "Status"}</span>
            </button>

            {showStatusPopover && (
              <div className="absolute right-0 mt-2 w-72 rounded-3xl border border-slate-200 bg-white p-4 text-xs shadow-elevated">
                <div className="flex items-center justify-between font-bold text-slate-900">
                  <span>Backend Engine</span>
                  <button
                    type="button"
                    onClick={() => void refreshStatus()}
                    className="inline-flex items-center gap-1 text-blue-600 hover:underline"
                  >
                    <RefreshCw className="h-3 w-3" /> Refresh
                  </button>
                </div>
                <p className="mt-1 text-slate-600">
                  {backendStatus.message} ({backendStatus.indexedChunks} indexed sections)
                </p>
                <div className="mt-3 border-t border-slate-100 pt-2.5">
                  <p className="font-bold text-slate-900">Anonymous Feedback</p>
                  <p className="mt-1 text-slate-600">
                    Session turns: {turns.length} · Rated:{" "}
                    {feedbackSummary?.total_feedback ?? 0} · Helpfulness:{" "}
                    {feedbackSummary?.helpfulness_pct ?? 0}%
                  </p>
                </div>
              </div>
            )}
          </div>
        </div>
      </header>

      {/* Main Content */}
      <main className="mx-auto max-w-6xl px-4 py-6 sm:px-6">
        {/* Cold Start / Empty Corpus Banner */}
        {!backendStatus.ready && (
          <div className="mb-5 flex flex-wrap items-center justify-between gap-3 rounded-3xl border border-blue-200 bg-white px-5 py-3.5 text-xs text-slate-700 shadow-card">
            <div className="flex items-center gap-2">
              {backendStatus.warmingUp ? (
                <Loader2 className="h-4 w-4 animate-spin text-blue-600" />
              ) : (
                <AlertCircle className="h-4 w-4 text-blue-600" />
              )}
              <span>
                {backendStatus.warmingUp
                  ? "Connecting to clinical backend (free-tier servers can take ~20–40s to wake up)..."
                  : backendStatus.message}
              </span>
            </div>
            <div className="flex gap-2">
              <button
                type="button"
                onClick={() => void refreshStatus()}
                className="rounded-full border border-slate-200 bg-slate-50 px-3.5 py-1.5 font-semibold text-slate-700 hover:bg-slate-100"
              >
                Reconnect
              </button>
              {!backendStatus.warmingUp && (
                <button
                  type="button"
                  onClick={() =>
                    void handleErrorAction({
                      kind: "empty_index",
                      statusCode: 503,
                      title: "",
                      message: "",
                    })
                  }
                  className="rounded-full bg-blue-600 px-4 py-1.5 font-semibold text-white hover:bg-blue-700"
                >
                  Load Sample Records
                </button>
              )}
            </div>
          </div>
        )}

        {/* Friendly API Error Banner */}
        {apiError && (
          <div className="mb-5 flex flex-wrap items-start justify-between gap-3 rounded-3xl border border-rose-200 bg-rose-50 p-4 text-sm text-rose-950 shadow-card">
            <div className="flex items-start gap-2.5">
              <AlertCircle className="mt-0.5 h-5 w-5 shrink-0 text-rose-600" />
              <div>
                <p className="font-bold text-rose-900">{apiError.title}</p>
                <p className="mt-0.5 text-xs text-rose-800">{apiError.message}</p>
              </div>
            </div>
            {apiError.actionLabel && (
              <button
                type="button"
                onClick={() => void handleErrorAction(apiError)}
                className="rounded-full bg-rose-600 px-4 py-2 text-xs font-semibold text-white transition hover:bg-rose-700"
              >
                {apiError.actionLabel}
              </button>
            )}
          </div>
        )}

        {/* SECTION 1: HOME (Compact Hero + Bento Snapshot) */}
        {activeTab === "home" && (
          <div className="space-y-6">
            <section className="rounded-3xl border border-slate-200 bg-white px-6 py-6 shadow-card sm:px-8">
              <div className="flex flex-wrap items-center justify-between gap-4">
                <div className="max-w-2xl">
                  <h1 className="text-2xl font-bold tracking-tight text-slate-900 sm:text-3xl">
                    Evidence-Grounded Clinical AI
                  </h1>
                  <p className="mt-1.5 text-sm text-slate-600">
                    Inspect structured patient vitals, interact with organ status pins, and stream
                    cited answers from synthetic reports and medical guidelines.
                  </p>
                </div>

                <div className="flex flex-wrap items-center gap-2.5">
                  <button
                    type="button"
                    onClick={() => setActiveTab("chat")}
                    className="inline-flex items-center gap-2 rounded-full bg-blue-600 px-5 py-2.5 text-xs font-bold text-white shadow-sm transition hover:bg-blue-700"
                  >
                    Open Hybrid RAG Chat
                    <ArrowRight className="h-4 w-4" />
                  </button>
                  <button
                    type="button"
                    onClick={() => setShowHowItWorks((v) => !v)}
                    className="inline-flex items-center gap-1.5 rounded-full border border-slate-200 bg-white px-4 py-2.5 text-xs font-semibold text-slate-700 transition hover:bg-slate-50"
                  >
                    <HelpCircle className="h-4 w-4 text-blue-600" />
                    How It Works
                  </button>
                </div>
              </div>

              {showHowItWorks && (
                <div className="mt-5 grid gap-3 border-t border-slate-100 pt-5 sm:grid-cols-3">
                  <div className="rounded-2xl bg-slate-50 p-3.5">
                    <span className="text-xs font-bold text-blue-600">1. Choose or Upload</span>
                    <p className="mt-1 text-xs text-slate-600">
                      Pick a synthetic patient (SYN-001 to SYN-003) below or upload your own report
                      inside Hybrid RAG Chat.
                    </p>
                  </div>
                  <div className="rounded-2xl bg-slate-50 p-3.5">
                    <span className="text-xs font-bold text-blue-600">2. Hybrid + Rerank Search</span>
                    <p className="mt-1 text-xs text-slate-600">
                      Pre-fusion patient filters combine FAISS semantic search, BM25 keywords, and
                      cross-encoder reranking.
                    </p>
                  </div>
                  <div className="rounded-2xl bg-slate-50 p-3.5">
                    <span className="text-xs font-bold text-blue-600">3. Grounded Citations</span>
                    <p className="mt-1 text-xs text-slate-600">
                      Answers stream token-by-token with lab pills and honest abstention when tests
                      are undocumented.
                    </p>
                  </div>
                </div>
              )}
            </section>

            <HealthSnapshotPanel
              activePatientId={activePatientId}
              uploadedFilename={uploadedFilename}
              turns={turns}
              onSelectPatient={setActivePatientId}
              onAskAboutOrgan={(q, pid) => void executeQuestion(q, pid)}
            />
          </div>
        )}

        {/* SECTION 2: HYBRID RAG CHAT */}
        {activeTab === "chat" && (
          <div className="grid gap-6 lg:grid-cols-12">
            {/* Left Rail: Upload + Sample Patients + Guidelines */}
            <div className="lg:col-span-4">
              <SampleSidebar
                activePatientId={activePatientId}
                onSelectPatient={setActivePatientId}
                onPickPrompt={(q, pid) => void executeQuestion(q, pid)}
                onUploadSuccess={(filename) => {
                  setUploadedFilename(filename);
                  setActivePatientId(null);
                  void refreshStatus();
                }}
                onOpenOverview={() => setActiveTab("home")}
                onApiError={(err) => setApiError(err)}
              />
            </div>

            {/* Right Main Streaming Workspace */}
            <div className="space-y-5 lg:col-span-8">
              <section className="rounded-3xl border border-slate-200 bg-white p-6 shadow-card">
                {/* Header row inside Chat: Record scope + Clean Single Patient | Clinician Toggle */}
                <div className="mb-4 flex flex-wrap items-center justify-between gap-3 border-b border-slate-100 pb-4">
                  <div>
                    <h2 className="text-base font-bold text-slate-900">Hybrid RAG Chat</h2>
                    <p className="text-xs text-slate-500">
                      {activePatientId
                        ? `Scoped strictly to ${activePatientId}`
                        : uploadedFilename
                        ? `Searching "${uploadedFilename}" & sample library`
                        : "Searching all sample records & medical guidelines"}
                    </p>
                  </div>

                  {/* Single Clean Patient | Clinician Switch (Only in Chat!) */}
                  <div
                    role="group"
                    aria-label="Answer View Mode"
                    className="inline-flex rounded-full border border-slate-200 bg-slate-100 p-1"
                  >
                    <button
                      type="button"
                      onClick={() => setViewMode("patient")}
                      className={`inline-flex items-center gap-1.5 rounded-full px-3.5 py-1.5 text-xs font-semibold transition ${
                        viewMode === "patient"
                          ? "bg-white text-blue-600 shadow-sm"
                          : "text-slate-600 hover:text-slate-900"
                      }`}
                    >
                      <User className="h-3.5 w-3.5" />
                      Patient
                    </button>
                    <button
                      type="button"
                      onClick={() => setViewMode("clinician")}
                      className={`inline-flex items-center gap-1.5 rounded-full px-3.5 py-1.5 text-xs font-semibold transition ${
                        viewMode === "clinician"
                          ? "bg-white text-blue-600 shadow-sm"
                          : "text-slate-600 hover:text-slate-900"
                      }`}
                    >
                      <Stethoscope className="h-3.5 w-3.5" />
                      Clinician
                    </button>
                  </div>
                </div>

                {/* 4 Adaptive Search Modes */}
                <div className="mb-3">
                  <div className="mb-2 flex flex-wrap items-center justify-between gap-2">
                    <span className="text-[11px] font-semibold uppercase tracking-wide text-slate-400">
                      Search Mode
                    </span>
                    <span className="text-xs text-slate-500">{activeModeInfo.shortDesc}</span>
                  </div>
                  <div className="grid grid-cols-2 gap-2 sm:grid-cols-4">
                    {RETRIEVAL_MODES.map((m) => {
                      const active = selectedMode === m.id;
                      return (
                        <button
                          key={m.id}
                          type="button"
                          onClick={() => setSelectedMode(m.id)}
                          className={`rounded-2xl border px-3 py-2 text-left text-xs font-semibold transition ${
                            active
                              ? "border-blue-600 bg-blue-600 text-white shadow-sm"
                              : "border-slate-200 bg-slate-50 text-slate-700 hover:border-blue-300 hover:bg-blue-50/40"
                          }`}
                        >
                          {m.label}
                        </button>
                      );
                    })}
                  </div>
                </div>

                {/* Query Composer Form */}
                <form
                  onSubmit={(e) => {
                    e.preventDefault();
                    void executeQuestion(queryInput);
                  }}
                  className="mt-3 space-y-3"
                >
                  <textarea
                    rows={3}
                    value={queryInput}
                    onChange={(e) => setQueryInput(e.target.value)}
                    placeholder={
                      activePatientId
                        ? `Ask about ${activePatientId} (e.g., lab values, medications, follow-up plan)...`
                        : "Ask a clinical or plain-language question about the sample records, uploaded report, or guidelines..."
                    }
                    className="w-full resize-none rounded-2xl border border-slate-200 bg-slate-50 p-3.5 text-sm text-slate-900 placeholder:text-slate-400 focus:border-blue-500 focus:bg-white focus:outline-none"
                  />

                  <div className="flex flex-wrap items-center justify-between gap-2">
                    <span className="text-[11px] text-slate-400">
                      Synthetic Demo Data Only — Not a Medical Diagnosis
                    </span>

                    <div className="flex items-center gap-2">
                      {loading && (
                        <button
                          type="button"
                          onClick={handleStopStreaming}
                          className="inline-flex items-center gap-1.5 rounded-full border border-rose-200 bg-rose-50 px-4 py-2 text-xs font-semibold text-rose-700 transition hover:bg-rose-100"
                        >
                          <Square className="h-3 w-3 fill-rose-600" />
                          Stop Generating
                        </button>
                      )}
                      <button
                        type="submit"
                        disabled={loading || !queryInput.trim()}
                        className="inline-flex items-center gap-2 rounded-full bg-blue-600 px-5 py-2.5 text-xs font-bold text-white shadow-sm transition hover:bg-blue-700 disabled:cursor-not-allowed disabled:opacity-50"
                      >
                        {loading ? (
                          <>
                            <Loader2 className="h-4 w-4 animate-spin" />
                            Streaming...
                          </>
                        ) : (
                          <>
                            <Send className="h-4 w-4" />
                            Ask Question
                          </>
                        )}
                      </button>
                    </div>
                  </div>
                </form>
              </section>

              {/* Answers Stream / Empty State */}
              {turns.length === 0 ? (
                <div className="rounded-3xl border border-dashed border-slate-200 bg-white p-10 text-center shadow-card">
                  <p className="text-sm font-bold text-slate-900">
                    Ready for real-time clinical Q&A
                  </p>
                  <p className="mx-auto mt-1.5 max-w-md text-xs leading-relaxed text-slate-500">
                    Upload a medical note at the top left, click any sample patient prompt, or ask
                    your own question above to stream cited summaries.
                  </p>
                </div>
              ) : (
                <div className="space-y-4">
                  {turns.map((turn) => (
                    <AnswerCard
                      key={turn.id}
                      turn={turn}
                      onStopStreaming={handleStopStreaming}
                      onUpdateTurn={handleUpdateTurn}
                      onRequestClinicianVerification={(t) =>
                        void executeQuestion(t.question, t.patientScopeId, true)
                      }
                      onFeedbackRecorded={() => void refreshStatus()}
                      onApiError={(err) => setApiError(err)}
                    />
                  ))}
                </div>
              )}
            </div>
          </div>
        )}

        {/* SECTION 3: ABOUT (Recruiter & Engineering Showcase) */}
        {activeTab === "about" && (
          <AboutSection onOpenChat={() => setActiveTab("chat")} />
        )}
      </main>
    </div>
  );
}
