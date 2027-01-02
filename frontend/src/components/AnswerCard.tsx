"use client";

import React, { useMemo, useState } from "react";
import ReactMarkdown from "react-markdown";
import remarkGfm from "remark-gfm";
import {
  AlertTriangle,
  CheckCircle2,
  ChevronDown,
  ChevronUp,
  Download,
  FileCheck2,
  Loader2,
  ShieldCheck,
  Square,
  ThumbsDown,
  ThumbsUp,
} from "lucide-react";
import {
  exportApprovedReport,
  sendAnonymizedFeedback,
  submitHumanReview,
  ClinicalApiError,
} from "@/lib/api";
import { getAnonymousSessionId } from "@/lib/analytics";
import { ChatTurn, FriendlyApiError } from "@/lib/types";

interface AnswerCardProps {
  turn: ChatTurn;
  onStopStreaming?: () => void;
  onUpdateTurn: (id: string, patch: Partial<ChatTurn>) => void;
  onRequestClinicianVerification: (turn: ChatTurn) => void;
  onFeedbackRecorded: () => void;
  onApiError: (err: FriendlyApiError) => void;
}

interface LabPill {
  label: string;
  value: string;
  level: "normal" | "borderline" | "attention";
  patientId?: string | null;
}

function normalizeClinicalMarkdown(raw: string): string {
  if (!raw) return "";
  return raw
    .replace(/\r\n/g, "\n")
    .replace(/(^|\s)\*{1}(Citations?|Sources?|References?|Note|Summary|Key Takeaways?):\*{2}/gim, "$1\n\n**$2:**")
    .replace(/\*{2}(Citations?|Sources?|References?):\*{1}(?!\*)/gim, "\n\n**$1:**")
    .replace(/\\([*_])/g, "$1")
    .trim();
}

function classifyMetricLevel(label: string, valText: string): "normal" | "borderline" | "attention" {
  const lowLabel = label.toLowerCase();
  const numMatch = valText.match(/(\d+(?:\.\d+)?)/);
  const num = numMatch ? parseFloat(numMatch[1]) : NaN;

  if (lowLabel.includes("hba1c") && !Number.isNaN(num)) {
    return num >= 6.5 ? "attention" : num >= 5.7 ? "borderline" : "normal";
  }
  if (lowLabel.includes("glucose") && !Number.isNaN(num)) {
    return num >= 126 ? "attention" : num >= 100 ? "borderline" : "normal";
  }
  if (lowLabel.includes("ldl") && !Number.isNaN(num)) {
    return num >= 130 ? "attention" : num >= 100 ? "borderline" : "normal";
  }
  if (lowLabel.includes("cholesterol") && !Number.isNaN(num)) {
    return num >= 200 ? "attention" : "normal";
  }
  if (lowLabel.includes("lvef") || lowLabel.includes("ejection")) {
    return !Number.isNaN(num) && num < 50 ? "attention" : "normal";
  }
  if (lowLabel.includes("troponin")) {
    return !Number.isNaN(num) && num >= 16 ? "attention" : "normal";
  }
  if (lowLabel.includes("spo2") || lowLabel.includes("oxygen")) {
    return !Number.isNaN(num) && num < 95 ? "attention" : "normal";
  }
  if (lowLabel.includes("crp")) {
    return !Number.isNaN(num) && num >= 10 ? "attention" : "normal";
  }
  if (lowLabel.includes("egfr")) {
    return !Number.isNaN(num) && num < 60 ? "attention" : num < 90 ? "borderline" : "normal";
  }
  if (lowLabel.includes("blood pressure") || lowLabel === "bp") {
    const sys = parseInt(valText.split("/")[0] || "", 10);
    return !Number.isNaN(sys) && sys >= 140 ? "attention" : sys >= 130 ? "borderline" : "normal";
  }
  if (/above|elevated|high|pneumonia|conflicted/i.test(valText)) {
    return "attention";
  }
  return "normal";
}

function extractLabPills(turn: ChatTurn, isAbstained: boolean): LabPill[] {
  if (turn.structuredOutput?.findings && turn.structuredOutput.findings.length > 0) {
    return turn.structuredOutput.findings.slice(0, 8).map((f) => {
      const valueStr = `${f.value}${f.unit ? ` ${f.unit}` : ""}`;
      const level =
        f.status === "conflicted" || f.status === "unverified"
          ? "borderline"
          : classifyMetricLevel(f.metric_or_topic, valueStr);
      return {
        label: f.metric_or_topic,
        value: valueStr,
        level,
        patientId: f.patient_id,
      };
    });
  }

  if (isAbstained || !turn.answer) return [];

  const text = turn.answer;
  const pills: LabPill[] = [];
  const seen = new Set<string>();

  const patterns: Array<{ label: string; regex: RegExp }> = [
    { label: "HbA1c", regex: /\bHbA1c[^0-9\n]{0,18}(\d+(?:\.\d+)?\s*%)/i },
    { label: "Fasting Glucose", regex: /\bfasting(?:\s+plasma)?\s+glucose[^0-9\n]{0,18}(\d+(?:\.\d+)?\s*mg\/dL)/i },
    { label: "LVEF", regex: /\b(?:LVEF|ejection fraction)[^0-9\n]{0,24}(\d+(?:\.\d+)?\s*%)/i },
    { label: "Troponin I", regex: /\btroponin\s*I?[^0-9\n]{0,24}(\d+(?:\.\d+)?\s*ng\/L)/i },
    { label: "Blood Pressure", regex: /\b(?:blood pressure|BP)[^0-9\n]{0,16}(\d{2,3}\/\d{2,3}\s*mmHg)/i },
    { label: "SpO2", regex: /\b(?:SpO2|oxygen saturation)[^0-9\n]{0,20}(\d{2,3}\s*%)/i },
    { label: "eGFR", regex: /\beGFR[^0-9\n]{0,18}(\d+(?:\.\d+)?(?:\s*mL\/min\/1\.73m²)?)/i },
    { label: "LDL Cholesterol", regex: /\bLDL(?:\s+cholesterol)?[^0-9\n]{0,16}(\d+(?:\.\d+)?\s*mg\/dL)/i },
    { label: "CRP", regex: /\bCRP[^0-9\n]{0,14}(\d+(?:\.\d+)?\s*mg\/L)/i },
    { label: "WBC", regex: /\bWBC|white blood cell count[^0-9\n]{0,18}(\d+(?:\.\d+)?\s*(?:×10⁹\/L|x10\^9\/L|K\/uL)?)/i },
  ];

  for (const p of patterns) {
    const m = text.match(p.regex);
    if (m && m[1] && !seen.has(p.label)) {
      seen.add(p.label);
      const val = m[1].trim();
      pills.push({
        label: p.label,
        value: val,
        level: classifyMetricLevel(p.label, val),
      });
    }
  }
  return pills.slice(0, 6);
}

const PILL_STYLES: Record<"normal" | "borderline" | "attention", string> = {
  normal: "border-emerald-200 bg-emerald-50 text-emerald-800",
  borderline: "border-amber-200 bg-amber-50 text-amber-800",
  attention: "border-rose-200 bg-rose-50 text-rose-800",
};

const PILL_DOT_STYLES: Record<"normal" | "borderline" | "attention", string> = {
  normal: "bg-emerald-500",
  borderline: "bg-amber-500",
  attention: "bg-rose-500",
};

const PILL_BADGE_TEXT: Record<"normal" | "borderline" | "attention", string> = {
  normal: "Normal",
  borderline: "Monitor",
  attention: "Attention",
};

export default function AnswerCard({
  turn,
  onStopStreaming,
  onUpdateTurn,
  onRequestClinicianVerification,
  onFeedbackRecorded,
  onApiError,
}: AnswerCardProps) {
  const [showSources, setShowSources] = useState(turn.viewMode === "clinician");
  const [commentOpen, setCommentOpen] = useState(false);
  const [commentText, setCommentText] = useState("");
  const [submittingFb, setSubmittingFb] = useState(false);
  const [busyHitl, setBusyHitl] = useState(false);

  const isAbstained =
    !turn.isStreaming &&
    (turn.structuredOutput?.status === "abstained" ||
      /not documented|not present|don't have enough|insufficient evidence|outside.*scope|not included in/i.test(
        turn.answer
      ));

  const cleanedMarkdown = useMemo(() => normalizeClinicalMarkdown(turn.answer), [turn.answer]);
  const labPills = useMemo(() => extractLabPills(turn, isAbstained), [turn, isAbstained]);
  const missingList = turn.structuredOutput?.missing_evidence || [];

  async function handleFeedback(helpful: boolean) {
    setSubmittingFb(true);
    try {
      await sendAnonymizedFeedback({
        helpful,
        view_mode: turn.viewMode,
        retrieval_mode: turn.selectedMode,
        mode_used: turn.modeUsed,
        latency_ms: turn.totalLatencyMs,
        comment: commentText.trim() || undefined,
        session_id: getAnonymousSessionId(),
      });
      onUpdateTurn(turn.id, {
        feedbackSubmitted: helpful ? "helpful" : "not_helpful",
      });
      setCommentOpen(false);
      onFeedbackRecorded();
    } catch (err) {
      if (err instanceof ClinicalApiError) onApiError(err.info);
    } finally {
      setSubmittingFb(false);
    }
  }

  async function handleApproveAndUnlock() {
    setBusyHitl(true);
    try {
      const rev = await submitHumanReview({
        thread_id: turn.threadId,
        decision: "approved",
        reviewer: "Clinician Demo",
        notes: "Reviewed cited evidence in Clinician View",
      });
      onUpdateTurn(turn.id, {
        approvalStatus: rev.approval_status || "approved",
        pendingReview: false,
        reviewedSummary: rev.reviewed_summary || turn.answer,
      });
    } catch (err) {
      if (err instanceof ClinicalApiError) onApiError(err.info);
    } finally {
      setBusyHitl(false);
    }
  }

  async function handleExport() {
    setBusyHitl(true);
    try {
      const exp = await exportApprovedReport({
        thread_id: turn.threadId,
        format: "json",
      });
      onUpdateTurn(turn.id, { exportedReport: exp });
      const blob = new Blob([JSON.stringify(exp, null, 2)], {
        type: "application/json",
      });
      const url = URL.createObjectURL(blob);
      const a = document.createElement("a");
      a.href = url;
      a.download = `clinical-summary-${turn.threadId}.json`;
      a.click();
      URL.revokeObjectURL(url);
    } catch (err) {
      if (err instanceof ClinicalApiError) onApiError(err.info);
    } finally {
      setBusyHitl(false);
    }
  }

  return (
    <article className="rounded-3xl border border-slate-200 bg-white p-6 shadow-card transition-all">
      {/* Header */}
      <div className="flex flex-wrap items-start justify-between gap-3 border-b border-slate-100 pb-4">
        <div className="min-w-0 flex-1">
          <div className="flex items-center gap-2">
            <span className="inline-flex items-center rounded-full bg-slate-100 px-2.5 py-0.5 text-[10px] font-semibold uppercase tracking-wide text-slate-700">
              {turn.patientScopeId ? `Record: ${turn.patientScopeId}` : "All Demo Records"}
            </span>
            {turn.streamStage === "stopped" && (
              <span className="rounded-full bg-rose-50 px-2.5 py-0.5 text-[10px] font-semibold text-rose-700">
                Stopped early
              </span>
            )}
          </div>
          <h3 className="mt-1.5 text-base font-bold tracking-tight text-slate-900">
            {turn.question}
          </h3>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          {turn.isStreaming ? (
            <>
              <span className="inline-flex items-center gap-1.5 rounded-full border border-blue-200 bg-blue-50 px-3 py-1 text-[11px] font-semibold text-blue-700">
                <Loader2 className="h-3.5 w-3.5 animate-spin text-blue-600" />
                {turn.streamStage === "searching"
                  ? "Searching records..."
                  : "Streaming answer..."}
              </span>
              {onStopStreaming && (
                <button
                  type="button"
                  onClick={onStopStreaming}
                  className="inline-flex items-center gap-1.5 rounded-full border border-rose-200 bg-rose-50 px-3 py-1 text-[11px] font-semibold text-rose-700 transition hover:bg-rose-100"
                >
                  <Square className="h-3 w-3 fill-rose-600" />
                  Stop Generating
                </button>
              )}
            </>
          ) : (
            <span
              title={turn.modeReason}
              className="inline-flex items-center gap-1.5 rounded-full border border-blue-200 bg-blue-50 px-3 py-1 text-[11px] font-semibold text-blue-700"
            >
              <ShieldCheck className="h-3.5 w-3.5 text-blue-600" />
              Mode used: {turn.modeLabel}
              {turn.totalLatencyMs > 0 ? ` · ${Math.round(turn.totalLatencyMs)} ms` : ""}
            </span>
          )}
        </div>
      </div>

      {/* Body */}
      <div className="mt-4 space-y-4">
        {turn.streamStage === "searching" && !cleanedMarkdown ? (
          <div className="space-y-2.5 py-2">
            <div className="h-3.5 w-3/4 animate-pulse rounded-full bg-slate-100" />
            <div className="h-3.5 w-1/2 animate-pulse rounded-full bg-slate-100" />
          </div>
        ) : isAbstained ? (
          <div className="flex items-start gap-3 rounded-2xl border border-rose-200 bg-rose-50 p-4 text-sm text-rose-950">
            <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0 text-rose-600" />
            <div className="min-w-0 flex-1">
              <p className="text-xs font-bold uppercase tracking-wide text-rose-800">
                Not documented in available record
              </p>
              <div className="clinical-prose mt-1.5">
                <ReactMarkdown remarkPlugins={[remarkGfm]}>{cleanedMarkdown}</ReactMarkdown>
              </div>
            </div>
          </div>
        ) : (
          <div>
            <div className="mb-1.5 flex items-center justify-between">
              <span className="text-[11px] font-semibold uppercase tracking-wider text-slate-400">
                {turn.viewMode === "patient"
                  ? "Plain-Language Summary"
                  : "Clinical Evidence Summary"}
              </span>
              {typeof turn.ttftMs === "number" && turn.ttftMs > 0 && !turn.isStreaming && (
                <span className="text-[11px] text-slate-400">
                  First token {Math.round(turn.ttftMs)} ms
                </span>
              )}
            </div>

            <div className="clinical-prose rounded-2xl border border-slate-200/80 bg-slate-50/70 p-4">
              <ReactMarkdown remarkPlugins={[remarkGfm]}>{cleanedMarkdown}</ReactMarkdown>
              {turn.isStreaming && <span className="streaming-cursor" aria-hidden="true" />}
            </div>
          </div>
        )}

        {/* Lab Pills */}
        {labPills.length > 0 && (
          <div>
            <p className="mb-2 text-[11px] font-semibold uppercase tracking-wider text-slate-400">
              Documented Labs & Key Values
            </p>
            <div className="flex flex-wrap gap-2">
              {labPills.map((pill, idx) => (
                <div
                  key={`${pill.label}-${idx}`}
                  className={`inline-flex items-center gap-2 rounded-2xl border px-3 py-1.5 text-xs ${PILL_STYLES[pill.level]}`}
                >
                  <span
                    className={`h-2 w-2 rounded-full ${PILL_DOT_STYLES[pill.level]}`}
                    aria-hidden="true"
                  />
                  <span className="font-semibold">{pill.label}:</span>
                  <span className="font-medium">{pill.value}</span>
                  <span className="rounded-full bg-white px-2 py-0.5 text-[10px] font-semibold uppercase tracking-wide">
                    {PILL_BADGE_TEXT[pill.level]}
                  </span>
                </div>
              ))}
            </div>
          </div>
        )}

        {/* Clinician Cards */}
        {turn.viewMode === "clinician" && !turn.isStreaming && (
          <div className="grid gap-3 sm:grid-cols-2">
            <div
              className={`rounded-2xl border p-4 ${
                isAbstained || missingList.length > 0
                  ? "border-amber-200 bg-amber-50"
                  : "border-slate-200 bg-slate-50"
              }`}
            >
              <h4 className="text-[11px] font-semibold uppercase tracking-wide text-slate-500">
                Missing Info & Abstentions
              </h4>
              {missingList.length > 0 ? (
                <ul className="mt-1.5 list-disc space-y-1 pl-4 text-xs text-amber-900">
                  {missingList.map((m, i) => (
                    <li key={i}>{m}</li>
                  ))}
                </ul>
              ) : isAbstained ? (
                <p className="mt-1.5 text-xs text-amber-900">
                  Answer withheld cleanly because the requested fact is absent from the retrieved
                  record.
                </p>
              ) : (
                <p className="mt-1.5 text-xs text-slate-600">
                  No evidence gaps flagged for this query within retrieved passages.
                </p>
              )}
            </div>

            <div className="rounded-2xl border border-slate-200 bg-slate-50 p-4">
              <h4 className="text-[11px] font-semibold uppercase tracking-wide text-slate-500">
                Suggested Follow-ups & HITL Export
              </h4>
              <p className="mt-1.5 text-xs leading-relaxed text-slate-600">
                Verify cited intervals against the primary clinical report before exporting.
              </p>
              <div className="mt-3 flex flex-wrap gap-2">
                {turn.pendingReview ? (
                  <button
                    type="button"
                    disabled={busyHitl}
                    onClick={handleApproveAndUnlock}
                    className="inline-flex items-center gap-1.5 rounded-full bg-blue-600 px-3.5 py-1.5 text-xs font-semibold text-white transition hover:bg-blue-700 disabled:opacity-50"
                  >
                    <FileCheck2 className="h-3.5 w-3.5" />
                    {busyHitl ? "Approving..." : "Approve & Unlock Export"}
                  </button>
                ) : turn.approvalStatus === "approved" ? (
                  <button
                    type="button"
                    disabled={busyHitl}
                    onClick={handleExport}
                    className="inline-flex items-center gap-1.5 rounded-full bg-sky-600 px-3.5 py-1.5 text-xs font-semibold text-white transition hover:bg-sky-700 disabled:opacity-50"
                  >
                    <Download className="h-3.5 w-3.5" />
                    {busyHitl ? "Exporting..." : "Export Report (.json)"}
                  </button>
                ) : (
                  <button
                    type="button"
                    onClick={() => onRequestClinicianVerification(turn)}
                    className="inline-flex items-center gap-1.5 rounded-full border border-slate-300 bg-white px-3.5 py-1.5 text-xs font-semibold text-slate-700 transition hover:bg-slate-100"
                  >
                    <CheckCircle2 className="h-3.5 w-3.5 text-blue-600" />
                    Verify & Prepare Report Export
                  </button>
                )}
              </div>
              {turn.exportedReport && (
                <p className="mt-2 text-[11px] font-medium text-emerald-700">
                  Approved summary exported ({turn.exportedReport.status}).
                </p>
              )}
            </div>
          </div>
        )}
      </div>

      {/* Collapsible Citations */}
      <div className="mt-4 border-t border-slate-100 pt-3">
        <button
          type="button"
          onClick={() => setShowSources((prev) => !prev)}
          className="inline-flex items-center gap-1.5 text-xs font-semibold text-slate-700 hover:text-slate-900"
        >
          {showSources ? <ChevronUp className="h-4 w-4" /> : <ChevronDown className="h-4 w-4" />}
          <span>Citations & Source Excerpts ({turn.citations.length})</span>
        </button>

        {showSources && (
          <div className="mt-2.5 space-y-2">
            {turn.citations.length === 0 ? (
              <p className="text-xs text-slate-500">No supporting document sections matched.</p>
            ) : (
              turn.citations.map((c, idx) => (
                <div
                  key={`${c.chunk_id || idx}`}
                  className="rounded-2xl border border-slate-200 bg-slate-50 p-3 text-xs"
                >
                  <div className="flex flex-wrap items-center justify-between gap-2 font-semibold text-slate-900">
                    <span>
                      [{idx + 1}] {c.document_id || c.source || "Document"}
                      {c.section ? ` · ${c.section}` : ""}
                    </span>
                    {typeof c.relevance_score === "number" && (
                      <span className="rounded-full bg-white px-2.5 py-0.5 text-[10px] font-semibold text-slate-600 ring-1 ring-slate-200">
                        Match: {Math.round(c.relevance_score * 100)}%
                      </span>
                    )}
                  </div>
                  {c.text && <p className="mt-1.5 leading-relaxed text-slate-600">{c.text}</p>}
                </div>
              ))
            )}
          </div>
        )}
      </div>

      {/* Feedback */}
      {!turn.isStreaming && (
        <div className="mt-3 flex flex-wrap items-center justify-between gap-2 border-t border-slate-100 pt-3">
          {turn.feedbackSubmitted ? (
            <span className="text-xs font-semibold text-blue-700">
              Thank you — anonymous feedback recorded (no personal data stored).
            </span>
          ) : (
            <div className="flex flex-wrap items-center gap-2">
              <span className="text-xs text-slate-500">Was this helpful?</span>
              <button
                type="button"
                disabled={submittingFb}
                onClick={() => handleFeedback(true)}
                className="inline-flex items-center gap-1 rounded-full border border-slate-200 bg-white px-3 py-1 text-xs font-medium text-slate-700 transition hover:border-blue-300 hover:bg-blue-50 hover:text-blue-700"
              >
                <ThumbsUp className="h-3.5 w-3.5" />
                Helpful
              </button>
              <button
                type="button"
                disabled={submittingFb}
                onClick={() => setCommentOpen(true)}
                className="inline-flex items-center gap-1 rounded-full border border-slate-200 bg-white px-3 py-1 text-xs font-medium text-slate-700 transition hover:border-rose-300 hover:bg-rose-50 hover:text-rose-700"
              >
                <ThumbsDown className="h-3.5 w-3.5" />
                Not Helpful
              </button>
            </div>
          )}
        </div>
      )}

      {commentOpen && !turn.feedbackSubmitted && (
        <div className="mt-2.5 flex flex-wrap gap-2">
          <input
            type="text"
            value={commentText}
            onChange={(e) => setCommentText(e.target.value)}
            maxLength={180}
            placeholder="Optional 1-line note (avoid personal info)"
            className="min-w-[220px] flex-1 rounded-xl border border-slate-200 px-3 py-1.5 text-xs text-slate-900 focus:border-blue-500 focus:outline-none"
          />
          <button
            type="button"
            disabled={submittingFb}
            onClick={() => handleFeedback(false)}
            className="rounded-full bg-slate-900 px-4 py-1.5 text-xs font-semibold text-white hover:bg-slate-800"
          >
            Submit Feedback
          </button>
        </div>
      )}
    </article>
  );
}
