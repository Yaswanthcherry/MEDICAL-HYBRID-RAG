"use client";

import React, { useRef, useState } from "react";
import {
  Activity,
  BookOpen,
  CheckCircle2,
  FileUp,
  Loader2,
  Sparkles,
  UploadCloud,
  UserCheck,
  Users,
} from "lucide-react";
import { GUIDELINE_PROMPTS, SAMPLE_PATIENTS } from "@/lib/modes";
import { trackUiEvent } from "@/lib/analytics";
import { uploadClinicalFile, ClinicalApiError } from "@/lib/api";
import { FriendlyApiError } from "@/lib/types";

interface SampleSidebarProps {
  activePatientId: string | null;
  onSelectPatient: (pid: string | null) => void;
  onPickPrompt: (prompt: string, targetPatientId: string | null) => void;
  onUploadSuccess: (filename: string, chunksAdded: number, indexedChunks: number) => void;
  onOpenOverview: () => void;
  onApiError: (err: FriendlyApiError) => void;
}

const ALLOWED_EXTENSIONS = [".pdf", ".txt", ".md", ".docx"];

export default function SampleSidebar({
  activePatientId,
  onSelectPatient,
  onPickPrompt,
  onUploadSuccess,
  onOpenOverview,
  onApiError,
}: SampleSidebarProps) {
  const fileInputRef = useRef<HTMLInputElement | null>(null);
  const [uploading, setUploading] = useState(false);
  const [uploadProgressPct, setUploadProgressPct] = useState<number>(0);
  const [dragging, setDragging] = useState(false);
  const [uploadNotice, setUploadNotice] = useState<{
    filename: string;
    chunksAdded: number;
    indexedChunks: number;
    text: string;
  } | null>(null);

  async function processFile(file: File) {
    const dotIdx = file.name.lastIndexOf(".");
    const ext = dotIdx >= 0 ? file.name.slice(dotIdx).toLowerCase() : "";
    if (!ALLOWED_EXTENSIONS.includes(ext)) {
      onApiError({
        kind: "generic",
        statusCode: 422,
        title: "Unsupported file format",
        message: "Please drop or select a .pdf, .txt, .md, or .docx clinical note or lab summary.",
      });
      return;
    }

    if (file.size > 5 * 1024 * 1024) {
      onApiError({
        kind: "generic",
        statusCode: 413,
        title: "File is larger than 5 MB",
        message: "Please choose a compact clinical report or text note under 5 MB.",
      });
      return;
    }

    setUploading(true);
    setUploadProgressPct(25);
    setUploadNotice(null);

    const progressTimer = setInterval(() => {
      setUploadProgressPct((p) => (p < 85 ? p + 12 : p));
    }, 220);

    try {
      const res = await uploadClinicalFile(file);
      setUploadProgressPct(100);
      const added = Number(res.chunks_added ?? 0);
      const total = Number(res.indexed_chunks ?? 0);

      const text =
        added === 0
          ? `"${res.filename}" is already indexed — ready to query (${total} indexed sections).`
          : `Added "${res.filename}" (${added} new section${added === 1 ? "" : "s"} indexed) — ready to query.`;

      setUploadNotice({
        filename: res.filename,
        chunksAdded: added,
        indexedChunks: total,
        text,
      });
      trackUiEvent({
        event_type: "upload_completed",
        file_type: ext,
        chunks_added: added,
      });
      onUploadSuccess(res.filename, added, total);
    } catch (err) {
      if (err instanceof ClinicalApiError) {
        onApiError(err.info);
      } else {
        onApiError({
          kind: "generic",
          statusCode: 0,
          title: "Upload did not finish",
          message: "Please check that the backend is reachable and try uploading again.",
        });
      }
    } finally {
      clearInterval(progressTimer);
      setUploading(false);
      setTimeout(() => setUploadProgressPct(0), 600);
      if (fileInputRef.current) fileInputRef.current.value = "";
    }
  }

  function handleFileChange(e: React.ChangeEvent<HTMLInputElement>) {
    const file = e.target.files?.[0];
    if (file) void processFile(file);
  }

  function handleDrop(e: React.DragEvent<HTMLLabelElement>) {
    e.preventDefault();
    e.stopPropagation();
    setDragging(false);
    if (uploading) return;
    const file = e.dataTransfer.files?.[0];
    if (file) void processFile(file);
  }

  return (
    <aside className="space-y-4">
      {/* 1. TOP Upload Report Card */}
      <section className="rounded-3xl border border-slate-200 bg-white p-4 shadow-card">
        <div className="mb-2 flex items-center justify-between gap-2">
          <div className="flex items-center gap-2">
            <div className="flex h-7 w-7 items-center justify-center rounded-xl bg-blue-50 text-blue-600">
              <FileUp className="h-4 w-4" />
            </div>
            <h2 className="text-sm font-bold text-slate-900">Upload Report</h2>
          </div>
          <span className="rounded-full bg-slate-100 px-2 py-0.5 text-[10px] font-semibold text-slate-600">
            PDF · TXT · MD · DOCX
          </span>
        </div>

        <input
          ref={fileInputRef}
          type="file"
          accept=".txt,.md,.pdf,.docx"
          onChange={handleFileChange}
          className="hidden"
          id="clinical-file-upload"
        />

        <label
          htmlFor="clinical-file-upload"
          onDragOver={(e) => {
            e.preventDefault();
            if (!uploading) setDragging(true);
          }}
          onDragLeave={(e) => {
            e.preventDefault();
            setDragging(false);
          }}
          onDrop={handleDrop}
          className={`flex cursor-pointer flex-col items-center justify-center rounded-2xl border-2 border-dashed px-3 py-4 text-center transition ${
            uploading
              ? "border-blue-400 bg-blue-50 text-blue-700"
              : dragging
              ? "border-blue-600 bg-blue-50 text-slate-900"
              : "border-slate-200 bg-slate-50 text-slate-700 hover:border-blue-400 hover:bg-blue-50/40"
          }`}
        >
          {uploading ? (
            <Loader2 className="mb-1.5 h-5 w-5 animate-spin text-blue-600" />
          ) : (
            <UploadCloud className="mb-1.5 h-5 w-5 text-blue-600" />
          )}
          <span className="text-xs font-semibold text-slate-900">
            {uploading
              ? "Indexing document..."
              : dragging
              ? "Drop report here"
              : "Drag & drop report or browse"}
          </span>
          <span className="mt-0.5 text-[11px] text-slate-500">
            Max 5 MB · Deduplicates identical notes
          </span>

          {uploading && (
            <div className="mt-2.5 h-1.5 w-full overflow-hidden rounded-full bg-blue-100">
              <div
                className="h-full rounded-full bg-blue-600 transition-all duration-200"
                style={{ width: `${uploadProgressPct}%` }}
              />
            </div>
          )}
        </label>

        {uploadNotice && (
          <div className="mt-3 space-y-2 rounded-2xl border border-emerald-200 bg-emerald-50 p-3 text-xs text-emerald-900">
            <div className="flex items-start gap-2">
              <UserCheck className="mt-0.5 h-4 w-4 shrink-0 text-emerald-700" />
              <span className="leading-snug">{uploadNotice.text}</span>
            </div>
            <button
              type="button"
              onClick={onOpenOverview}
              className="inline-flex items-center gap-1.5 rounded-full bg-white px-3 py-1 text-[11px] font-semibold text-emerald-800 shadow-sm ring-1 ring-emerald-200 transition hover:bg-emerald-100"
            >
              <Activity className="h-3.5 w-3.5" />
              View on Home Overview
            </button>
          </div>
        )}
      </section>

      {/* 2. Clickable Sample Patient Records */}
      <section className="rounded-3xl border border-slate-200 bg-white p-4 shadow-card">
        <div className="mb-3 flex items-center justify-between">
          <div className="flex items-center gap-2">
            <Users className="h-4 w-4 text-blue-600" />
            <h2 className="text-sm font-bold text-slate-900">Sample Patient Records</h2>
          </div>
          <span className="rounded-full bg-blue-50 px-2.5 py-0.5 text-[10px] font-semibold text-blue-700">
            Guest Demo
          </span>
        </div>

        <button
          type="button"
          onClick={() => {
            trackUiEvent({ event_type: "sample_click", sample_target: "all_records" });
            onSelectPatient(null);
          }}
          className={`mb-2.5 flex w-full items-center justify-between rounded-2xl border px-3 py-2 text-left text-xs font-semibold transition ${
            activePatientId === null
              ? "border-blue-600 bg-blue-600 text-white shadow-sm"
              : "border-slate-200 bg-slate-50 text-slate-700 hover:bg-slate-100"
          }`}
        >
          <span>All Demo Records & Guidelines</span>
          {activePatientId === null && <CheckCircle2 className="h-4 w-4 text-white" />}
        </button>

        <div className="space-y-2.5">
          {SAMPLE_PATIENTS.map((pt) => {
            const isSelected = activePatientId === pt.id;
            return (
              <div
                key={pt.id}
                className={`rounded-2xl border p-3 transition ${
                  isSelected
                    ? "border-blue-500 bg-blue-50/40 ring-1 ring-blue-500/20"
                    : "border-slate-200 bg-white hover:border-slate-300"
                }`}
              >
                <button
                  type="button"
                  onClick={() => {
                    trackUiEvent({ event_type: "sample_click", sample_target: pt.id });
                    onSelectPatient(pt.id);
                  }}
                  className="w-full text-left"
                >
                  <div className="flex items-center justify-between gap-2">
                    <span className="text-xs font-bold text-slate-900">
                      {pt.id} · {pt.name}
                    </span>
                    <span className="rounded-full bg-slate-100 px-2 py-0.5 text-[10px] font-semibold text-slate-600">
                      {pt.specialty}
                    </span>
                  </div>
                  <p className="mt-1 text-xs leading-relaxed text-slate-600">{pt.summary}</p>
                </button>

                <div className="mt-2.5 flex flex-col gap-1.5">
                  {pt.suggestedPrompts.map((q) => (
                    <button
                      key={q}
                      type="button"
                      onClick={() => {
                        trackUiEvent({ event_type: "sample_click", sample_target: pt.id });
                        onPickPrompt(q, pt.id);
                      }}
                      className="rounded-xl border border-slate-200 bg-slate-50 px-2.5 py-1.5 text-left text-[11px] text-slate-700 transition hover:border-blue-300 hover:bg-blue-50 hover:text-blue-800"
                    >
                      {q}
                    </button>
                  ))}
                  <button
                    type="button"
                    onClick={() => {
                      trackUiEvent({ event_type: "sample_click", sample_target: pt.id });
                      onPickPrompt(pt.abstentionPrompt, pt.id);
                    }}
                    className="rounded-xl border border-rose-200 bg-rose-50 px-2.5 py-1.5 text-left text-[11px] font-medium text-rose-800 transition hover:bg-rose-100"
                    title="Tests honest abstention when information is absent"
                  >
                    Safety check: {pt.abstentionPrompt}
                  </button>
                </div>
              </div>
            );
          })}
        </div>
      </section>

      {/* 3. Clinical Guidelines Quick Prompts */}
      <section className="rounded-3xl border border-slate-200 bg-white p-4 shadow-card">
        <div className="mb-2.5 flex items-center gap-2">
          <BookOpen className="h-4 w-4 text-blue-600" />
          <h2 className="text-sm font-bold text-slate-900">Clinical Guideline Prompts</h2>
        </div>
        <div className="space-y-2">
          {GUIDELINE_PROMPTS.map((item) => (
            <button
              key={item.title}
              type="button"
              onClick={() => {
                trackUiEvent({ event_type: "sample_click", sample_target: "guideline" });
                onPickPrompt(item.question, null);
              }}
              className="flex w-full items-start gap-2 rounded-2xl border border-slate-200 bg-slate-50 p-3 text-left transition hover:border-blue-300 hover:bg-blue-50"
            >
              <Sparkles className="mt-0.5 h-3.5 w-3.5 shrink-0 text-blue-600" />
              <div>
                <div className="text-xs font-bold text-slate-900">{item.title}</div>
                <div className="mt-0.5 text-[11px] leading-snug text-slate-600">
                  {item.question}
                </div>
              </div>
            </button>
          ))}
        </div>
      </section>
    </aside>
  );
}
