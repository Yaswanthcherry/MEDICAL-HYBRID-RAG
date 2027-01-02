"use client";

import React from "react";
import {
  ArrowUpRight,
  Cpu,
  Database,
  ExternalLink,
  Layers,
  Lock,
  ShieldAlert,
  ShieldCheck,
  Zap,
} from "lucide-react";

interface AboutSectionProps {
  onOpenChat: () => void;
}

const VERIFIED_HIGHLIGHTS = [
  {
    metric: "0.50 → 1.00",
    label: "Recall@5",
    detail: "Pre-fusion FAISS + BM25 ACL filters & clinical abbreviation expansion (Day 26)",
    tone: "text-emerald-700 bg-emerald-50 border-emerald-200",
  },
  {
    metric: "0.60 → 0.00",
    label: "Cross-Patient Leakage",
    detail: "Strict metadata isolation before RRF fusion + SYN-XXX drift guard (Day 26)",
    tone: "text-blue-700 bg-blue-50 border-blue-200",
  },
  {
    metric: "-70.0%",
    label: "Mean Latency (Cache)",
    detail: "805.35 ms → 241.28 ms via ACL-scoped Semantic Caching (Day 7 & 24)",
    tone: "text-sky-700 bg-sky-50 border-sky-200",
  },
  {
    metric: "14 / 14",
    label: "Adversarial Blocked",
    detail: "OWASP prompt-injection, secret extraction & cross-patient ACL probes (Day 21)",
    tone: "text-amber-700 bg-amber-50 border-amber-200",
  },
  {
    metric: "38 / 38",
    label: "Offline Pytest Suite",
    detail: "71%+ code coverage, ruff=0, bandit=0, CI quality gates (Days 22–31)",
    tone: "text-slate-800 bg-slate-100 border-slate-200",
  },
];

const PIPELINE_STAGES = [
  {
    icon: Lock,
    title: "1. Tenant Scope & Security Guardrails",
    desc: "FastAPI validates API key scopes (API_KEY_SCOPES), enforces rate limits/body caps, and screens queries for prompt injection or cross-patient ACL leaks before retrieval.",
  },
  {
    icon: Database,
    title: "2. Hybrid Search (FAISS + BM25 + RRF)",
    desc: "Pre-fusion metadata filtering isolates records first, then fuses dense SentenceTransformer vectors (all-MiniLM-L6-v2) with Okapi BM25 lexical matching using Reciprocal Rank Fusion (k=60).",
  },
  {
    icon: Layers,
    title: "3. Cross-Encoder Rerank & Adaptive Routing",
    desc: "MiniLM cross-encoder reranking scores clinical relevance, while adaptive modes dynamically balance Fast Lookup, Clinical Deep Dive, and Evidence-Checked verification.",
  },
  {
    icon: Cpu,
    title: "4. Grounded Synthesis, SSE Streaming & HITL",
    desc: "Groq LLM streams tokens over /query/stream with TTFT telemetry, Pydantic v2 evidence validation, missing-fact abstention, and SQLite-backed Human-in-the-Loop report approval.",
  },
];

const TECH_STACK = [
  "Python 3.12",
  "FastAPI",
  "LangGraph",
  "FAISS",
  "Rank-BM25",
  "SentenceTransformers",
  "Cross-Encoder Reranker",
  "Groq Llama 3",
  "Pydantic v2",
  "SQLite Checkpointing",
  "Next.js 15 App Router",
  "Tailwind CSS",
];

export default function AboutSection({ onOpenChat }: AboutSectionProps) {
  return (
    <div className="space-y-6">
      {/* Architecture Header Card */}
      <section className="rounded-3xl border border-slate-200 bg-white p-6 shadow-card sm:p-8">
        <div className="flex flex-wrap items-start justify-between gap-4">
          <div className="max-w-2xl">
            <span className="inline-flex items-center gap-1.5 rounded-full border border-blue-200 bg-blue-50 px-3 py-1 text-xs font-semibold text-blue-700">
              <Zap className="h-3.5 w-3.5" />
              Production Engineering & RAG Architecture
            </span>
            <h2 className="mt-3 text-2xl font-bold tracking-tight text-slate-900">
              Inside MedClarity Hybrid Medical RAG
            </h2>
            <p className="mt-2 text-sm leading-relaxed text-slate-600">
              Built end-to-end across 30+ engineering milestones to eliminate the core failure
              modes of clinical RAG: cross-patient leakage, terminology drift on medical
              abbreviations, ungrounded numeric fabrication, and brittle uncached latency.
            </p>
          </div>

          <div className="flex flex-wrap gap-2.5">
            <button
              type="button"
              onClick={onOpenChat}
              className="inline-flex items-center gap-1.5 rounded-full bg-blue-600 px-5 py-2.5 text-xs font-bold text-white shadow-sm transition hover:bg-blue-700"
            >
              Try Hybrid RAG Chat
              <ArrowUpRight className="h-4 w-4" />
            </button>
            <a
              href="https://github.com/Yaswanthcherry/MEDICAL-HYBRID-RAG"
              target="_blank"
              rel="noopener noreferrer"
              className="inline-flex items-center gap-1.5 rounded-full border border-slate-200 bg-white px-4 py-2.5 text-xs font-semibold text-slate-700 transition hover:bg-slate-50"
            >
              GitHub Repository
              <ExternalLink className="h-3.5 w-3.5" />
            </a>
          </div>
        </div>

        {/* Verified Benchmark Cards */}
        <div className="mt-6 grid gap-3.5 sm:grid-cols-2 lg:grid-cols-5">
          {VERIFIED_HIGHLIGHTS.map((item) => (
            <div
              key={item.label}
              className="rounded-2xl border border-slate-200 bg-slate-50/70 p-4"
            >
              <span
                className={`inline-flex rounded-full border px-2.5 py-0.5 text-[11px] font-bold ${item.tone}`}
              >
                {item.metric}
              </span>
              <h3 className="mt-2 text-xs font-bold text-slate-900">{item.label}</h3>
              <p className="mt-1 text-[11px] leading-relaxed text-slate-600">{item.detail}</p>
            </div>
          ))}
        </div>
      </section>

      {/* Pipeline Stages Grid */}
      <section className="grid gap-4 md:grid-cols-2">
        {PIPELINE_STAGES.map((stage) => {
          const Icon = stage.icon;
          return (
            <div
              key={stage.title}
              className="rounded-3xl border border-slate-200 bg-white p-6 shadow-card"
            >
              <div className="flex items-center gap-2.5">
                <div className="flex h-9 w-9 items-center justify-center rounded-2xl bg-blue-50 text-blue-600">
                  <Icon className="h-4 w-4" />
                </div>
                <h3 className="text-sm font-bold text-slate-900">{stage.title}</h3>
              </div>
              <p className="mt-2.5 text-xs leading-relaxed text-slate-600">{stage.desc}</p>
            </div>
          );
        })}
      </section>

      {/* Tech Stack + Honest Synthetic Safety Notice */}
      <section className="grid gap-5 lg:grid-cols-12">
        <div className="rounded-3xl border border-slate-200 bg-white p-6 shadow-card lg:col-span-7">
          <div className="flex items-center gap-2">
            <ShieldCheck className="h-4 w-4 text-blue-600" />
            <h3 className="text-sm font-bold text-slate-900">Technology Stack</h3>
          </div>
          <div className="mt-3.5 flex flex-wrap gap-2">
            {TECH_STACK.map((tech) => (
              <span
                key={tech}
                className="rounded-full border border-slate-200 bg-slate-50 px-3 py-1 text-xs font-medium text-slate-700"
              >
                {tech}
              </span>
            ))}
          </div>
        </div>

        <div className="rounded-3xl border border-rose-200 bg-rose-50/70 p-6 shadow-card lg:col-span-5">
          <div className="flex items-center gap-2">
            <ShieldAlert className="h-4 w-4 text-rose-600" />
            <h3 className="text-sm font-bold text-rose-900">
              Synthetic Data Only — Not a Medical Diagnosis
            </h3>
          </div>
          <p className="mt-2 text-xs leading-relaxed text-rose-900/90">
            All patient identities (`SYN-001` Aarav Mehta, `SYN-002` Nila Raman, `SYN-003` Dev
            Iyer), vitals, lab numbers, and hospital summaries in this showcase are fictional test
            fixtures built strictly for software verification and evaluation. Nothing displayed
            constitutes medical advice or diagnosis.
          </p>
        </div>
      </section>
    </div>
  );
}
