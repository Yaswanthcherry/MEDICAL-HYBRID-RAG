"use client";

import React, { useMemo, useState } from "react";
import dynamic from "next/dynamic";
import {
  Activity,
  ArrowUpRight,
  CalendarCheck2,
  CheckCircle2,
  Pill,
  ShieldAlert,
  Sparkles,
} from "lucide-react";
import { buildHealthProfileForWorkspace, ORGAN_METADATA } from "@/lib/healthData";
import { trackUiEvent } from "@/lib/analytics";
import { SAMPLE_PATIENTS } from "@/lib/modes";
import { ChatTurn, OrganSystemId, SeverityLevel, VitalMiniMetric } from "@/lib/types";

const HealthVisualizer3D = dynamic(() => import("./HealthVisualizer3D"), {
  ssr: false,
  loading: () => (
    <div className="flex h-[430px] items-center justify-center rounded-3xl border border-slate-200 bg-white text-xs text-slate-500">
      Loading anatomical cutaway...
    </div>
  ),
});

interface HealthSnapshotPanelProps {
  activePatientId: string | null;
  uploadedFilename: string | null;
  turns: ChatTurn[];
  onSelectPatient: (pid: string | null) => void;
  onAskAboutOrgan: (question: string, pid: string | null) => void;
}

const BADGE_STYLE: Record<
  SeverityLevel,
  { badge: string; bar: string; stroke: string; label: string }
> = {
  normal: {
    badge: "bg-emerald-50 text-emerald-700 border-emerald-200",
    bar: "bg-emerald-500",
    stroke: "#10B981",
    label: "Normal",
  },
  borderline: {
    badge: "bg-amber-50 text-amber-700 border-amber-200",
    bar: "bg-amber-500",
    stroke: "#F59E0B",
    label: "Monitor",
  },
  attention: {
    badge: "bg-rose-50 text-rose-700 border-rose-200",
    bar: "bg-rose-500",
    stroke: "#E11D48",
    label: "Attention",
  },
  undocumented: {
    badge: "bg-slate-100 text-slate-600 border-slate-200",
    bar: "bg-slate-300",
    stroke: "#94A3B8",
    label: "Not documented",
  },
};

function MiniSparkline({ values, stroke }: { values: number[]; stroke: string }) {
  if (!values || values.length < 2) {
    return <div className="mt-3 h-2 w-full rounded-full bg-slate-100" />;
  }
  const min = Math.min(...values);
  const max = Math.max(...values);
  const span = max - min || 1;
  const pts = values
    .map((v, i) => {
      const x = (i / (values.length - 1)) * 100;
      const y = 22 - ((v - min) / span) * 16;
      return `${x.toFixed(1)},${y.toFixed(1)}`;
    })
    .join(" ");

  return (
    <svg viewBox="0 0 100 26" className="mt-2.5 h-6 w-full overflow-visible">
      <polyline
        fill="none"
        stroke={stroke}
        strokeWidth="2.5"
        strokeLinecap="round"
        strokeLinejoin="round"
        points={pts}
      />
    </svg>
  );
}

export default function HealthSnapshotPanel({
  activePatientId,
  uploadedFilename,
  turns,
  onSelectPatient,
  onAskAboutOrgan,
}: HealthSnapshotPanelProps) {
  const [selectedOrgan, setSelectedOrgan] = useState<OrganSystemId>("heart");

  const effectivePatientId = activePatientId || (uploadedFilename ? null : "SYN-001");

  const profile = useMemo(
    () => buildHealthProfileForWorkspace(effectivePatientId, uploadedFilename, turns),
    [effectivePatientId, uploadedFilename, turns]
  );

  const activeNode = profile.organs[selectedOrgan] || profile.organs.heart;
  const nodeStyle = BADGE_STYLE[activeNode.severity];
  const overallStyle = BADGE_STYLE[profile.overallLevel];

  function handleSwitchPatient(pid: string) {
    trackUiEvent({ event_type: "sample_click", sample_target: pid });
    onSelectPatient(pid);
    if (pid === "SYN-001") setSelectedOrgan("metabolic");
    if (pid === "SYN-002") setSelectedOrgan("heart");
    if (pid === "SYN-003") setSelectedOrgan("lungs");
  }

  return (
    <section className="space-y-5">
      {/* Greeting & Crisp Patient Switcher */}
      <div className="flex flex-wrap items-center justify-between gap-4 rounded-3xl border border-slate-200 bg-white px-6 py-5 shadow-card">
        <div className="min-w-0">
          <div className="flex flex-wrap items-center gap-2.5">
            <h2 className="text-lg font-bold tracking-tight text-slate-900 sm:text-xl">
              Overview for {profile.greetingName}
            </h2>
            <span
              className={`inline-flex items-center rounded-full border px-2.5 py-0.5 text-xs font-semibold ${overallStyle.badge}`}
            >
              {overallStyle.label}
            </span>
          </div>
          <p className="mt-1 text-xs text-slate-500">{profile.subtitle}</p>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          {SAMPLE_PATIENTS.map((pt) => {
            const isActive = effectivePatientId === pt.id;
            return (
              <button
                key={pt.id}
                type="button"
                onClick={() => handleSwitchPatient(pt.id)}
                className={`rounded-full border px-3.5 py-1.5 text-xs font-semibold transition ${
                  isActive
                    ? "border-blue-600 bg-blue-600 text-white shadow-sm"
                    : "border-slate-200 bg-white text-slate-700 hover:border-blue-300 hover:bg-slate-50"
                }`}
              >
                {pt.id} · {pt.name.split(" ")[0]}
              </button>
            );
          })}
          {uploadedFilename && (
            <button
              type="button"
              onClick={() => onSelectPatient(null)}
              className={`rounded-full border px-3.5 py-1.5 text-xs font-semibold transition ${
                activePatientId === null
                  ? "border-blue-600 bg-blue-600 text-white shadow-sm"
                  : "border-slate-200 bg-white text-slate-700 hover:border-blue-300 hover:bg-slate-50"
              }`}
            >
              Uploaded Note
            </button>
          )}
        </div>
      </div>

      {/* Main 12-Col Bento Grid: Hero Anatomy Left + Vitals & Status Right */}
      <div className="grid gap-5 lg:grid-cols-12">
        {/* Left: Layered Anatomical Cutaway + Selected Organ Readout */}
        <div className="space-y-4 lg:col-span-5">
          <HealthVisualizer3D
            organs={profile.organs}
            selectedOrgan={selectedOrgan}
            onSelectOrgan={setSelectedOrgan}
          />

          <div className="rounded-3xl border border-slate-200 bg-white p-5 shadow-card">
            <div className="flex items-start justify-between gap-3">
              <div className="min-w-0">
                <p className="text-[11px] font-semibold uppercase tracking-wider text-slate-400">
                  Selected Region · {ORGAN_METADATA[selectedOrgan].shortLabel}
                </p>
                <h3 className="mt-0.5 text-sm font-bold text-slate-900">
                  {activeNode.title}
                </h3>
                <p className="mt-0.5 text-xs font-semibold text-blue-600">
                  {activeNode.headlineMetric}
                </p>
              </div>
              <span
                className={`shrink-0 rounded-full border px-2.5 py-0.5 text-[11px] font-semibold ${nodeStyle.badge}`}
              >
                {activeNode.severityLabel}
              </span>
            </div>

            {activeNode.documentedFindings.length > 0 ? (
              <ul className="mt-3 list-disc space-y-1.5 pl-4 text-xs leading-relaxed text-slate-700">
                {activeNode.documentedFindings.map((item, idx) => (
                  <li key={idx}>{item}</li>
                ))}
              </ul>
            ) : (
              <p className="mt-3 text-xs text-slate-500">
                Not documented in this patient report.
              </p>
            )}

            {activeNode.missingOrNotDocumented.length > 0 && (
              <div className="mt-3 rounded-2xl border border-amber-200 bg-amber-50 px-3.5 py-2.5 text-[11px] text-amber-900">
                <span className="font-semibold">Record boundaries: </span>
                {activeNode.missingOrNotDocumented.join(" • ")}
              </div>
            )}

            <p className="mt-3 text-xs leading-relaxed text-slate-600">
              {activeNode.patientGuidance}
            </p>
          </div>
        </div>

        {/* Right: Top Vital Mini-Cards + Clean Organ Status Bars */}
        <div className="space-y-5 lg:col-span-7">
          {/* 2x2 Vital Mini-Cards */}
          <div className="grid gap-4 sm:grid-cols-2">
            {profile.vitalsMiniCards.map((v: VitalMiniMetric) => {
              const st = BADGE_STYLE[v.severity];
              return (
                <div
                  key={v.id}
                  className="rounded-3xl border border-slate-200 bg-white p-5 shadow-card transition hover:border-blue-300"
                >
                  <div className="flex items-center justify-between gap-2">
                    <span className="text-xs font-semibold text-slate-600">{v.label}</span>
                    <span
                      className={`shrink-0 rounded-full border px-2.5 py-0.5 text-[10px] font-semibold ${st.badge}`}
                    >
                      {st.label}
                    </span>
                  </div>

                  <div className="mt-2.5 flex items-baseline gap-1.5">
                    <span
                      className={`font-bold tracking-tight ${
                        v.severity === "undocumented"
                          ? "text-base text-slate-400"
                          : "text-2xl text-slate-900"
                      }`}
                    >
                      {v.value}
                    </span>
                    {v.unit && (
                      <span className="text-xs font-medium text-slate-500">{v.unit}</span>
                    )}
                  </div>

                  <p className="mt-0.5 text-[11px] text-slate-500">{v.reference}</p>

                  {v.sparkline.length > 1 ? (
                    <MiniSparkline values={v.sparkline} stroke={st.stroke} />
                  ) : (
                    <div className="mt-3 h-2 w-full overflow-hidden rounded-full bg-slate-100">
                      <div
                        className={`h-full rounded-full ${st.bar}`}
                        style={{ width: `${v.progressPct}%` }}
                      />
                    </div>
                  )}
                </div>
              );
            })}
          </div>

          {/* Organ System Status Bars (Clean spacing, zero jammed text) */}
          <div className="rounded-3xl border border-slate-200 bg-white p-5 shadow-card">
            <div className="mb-4 flex flex-wrap items-center justify-between gap-2">
              <div className="flex items-center gap-2">
                <Activity className="h-4 w-4 text-blue-600" />
                <h3 className="text-sm font-bold text-slate-900">Organ System Status</h3>
              </div>
              <span className="text-[11px] text-slate-400">
                Click any system to inspect anatomy
              </span>
            </div>

            <div className="space-y-3">
              {(Object.keys(ORGAN_METADATA) as OrganSystemId[]).map((id) => {
                const org = profile.organs[id];
                const st = BADGE_STYLE[org.severity];
                const isSel = selectedOrgan === id;

                return (
                  <button
                    key={id}
                    type="button"
                    onClick={() => setSelectedOrgan(id)}
                    className={`w-full rounded-2xl border p-3.5 text-left transition ${
                      isSel
                        ? "border-blue-500 bg-blue-50/50 ring-1 ring-blue-500/20"
                        : "border-slate-200/80 bg-slate-50/70 hover:border-slate-300 hover:bg-white"
                    }`}
                  >
                    <div className="flex items-start justify-between gap-3">
                      <div className="min-w-0 flex-1">
                        <div className="flex flex-wrap items-baseline gap-x-2.5 gap-y-0.5">
                          <span className="text-xs font-bold text-slate-900">
                            {ORGAN_METADATA[id].shortLabel}
                          </span>
                          <span className="text-xs text-slate-600">
                            {org.headlineMetric}
                          </span>
                        </div>
                      </div>
                      <span
                        className={`shrink-0 rounded-full border px-2.5 py-0.5 text-[10px] font-semibold ${st.badge}`}
                      >
                        {org.severityLabel}
                      </span>
                    </div>

                    <div className="mt-2.5 h-2 w-full overflow-hidden rounded-full bg-slate-200/75">
                      <div
                        className={`h-full rounded-full transition-all duration-300 ${st.bar}`}
                        style={{
                          width: `${org.severity === "undocumented" ? 10 : org.statusPct}%`,
                        }}
                      />
                    </div>
                  </button>
                );
              })}
            </div>

            <p className="mt-4 text-xs leading-relaxed text-slate-600">
              {profile.overallSummary}
            </p>
          </div>
        </div>
      </div>

      {/* Bottom Bento Row: Checkups + Medications + Ask CTA */}
      <div className="grid gap-5 lg:grid-cols-12">
        <div className="rounded-3xl border border-slate-200 bg-white p-5 shadow-card lg:col-span-5">
          <div className="flex items-center gap-2">
            <CalendarCheck2 className="h-4 w-4 text-blue-600" />
            <h3 className="text-sm font-bold text-slate-900">
              Recommended Checkups & Follow-ups
            </h3>
          </div>
          <ul className="mt-3 space-y-2">
            {profile.checkupsChecklist.map((chk, idx) => (
              <li
                key={idx}
                className="flex items-start gap-2.5 rounded-2xl border border-slate-100 bg-slate-50 px-3.5 py-2.5 text-xs text-slate-700"
              >
                <CheckCircle2 className="mt-0.5 h-3.5 w-3.5 shrink-0 text-blue-600" />
                <span>{chk}</span>
              </li>
            ))}
          </ul>
        </div>

        <div className="rounded-3xl border border-slate-200 bg-white p-5 shadow-card lg:col-span-4">
          <div className="flex items-center gap-2">
            <Pill className="h-4 w-4 text-blue-600" />
            <h3 className="text-sm font-bold text-slate-900">Current Medications</h3>
          </div>

          {profile.medications.length > 0 ? (
            <div className="mt-3 flex flex-wrap gap-2">
              {profile.medications.map((med, i) => (
                <span
                  key={i}
                  className="inline-flex items-center gap-2 rounded-2xl border border-blue-200 bg-blue-50/70 px-3.5 py-2 text-xs font-medium text-slate-900"
                >
                  <span className="h-1.5 w-1.5 shrink-0 rounded-full bg-blue-600" />
                  {med}
                </span>
              ))}
            </div>
          ) : (
            <div className="mt-3 rounded-2xl border border-dashed border-slate-200 bg-slate-50 p-3.5 text-xs text-slate-500">
              None documented / No medication prescribed in this record.
            </div>
          )}

          <p className="mt-4 flex items-center gap-1.5 text-[11px] text-slate-400">
            <ShieldAlert className="h-3.5 w-3.5 text-rose-500" />
            Synthetic Demo Data Only — Not a Medical Diagnosis
          </p>
        </div>

        <div className="flex flex-col justify-between rounded-3xl border border-blue-500/20 bg-gradient-to-br from-blue-600 to-sky-500 p-5 text-white shadow-card lg:col-span-3">
          <div>
            <div className="inline-flex items-center gap-1.5 rounded-full bg-white/15 px-2.5 py-1 text-[11px] font-semibold">
              <Sparkles className="h-3 w-3" />
              Live Clinical Q&A
            </div>
            <h3 className="mt-3 text-base font-bold tracking-tight">
              Ask about {ORGAN_METADATA[selectedOrgan].shortLabel}
            </h3>
            <p className="mt-1 text-xs leading-relaxed text-blue-50">
              Stream cited answers with lab badges and source excerpts from this record.
            </p>
          </div>

          <button
            type="button"
            onClick={() =>
              onAskAboutOrgan(
                effectivePatientId
                  ? `Summarize ${effectivePatientId}'s ${activeNode.title.toLowerCase()} findings, medications, missing tests, and follow-up plan.`
                  : `What do the records or clinical guidelines say about ${activeNode.title.toLowerCase()}?`,
                effectivePatientId
              )
            }
            className="mt-4 inline-flex w-full items-center justify-center gap-1.5 rounded-2xl bg-white px-4 py-2.5 text-xs font-bold text-blue-700 shadow-sm transition hover:bg-slate-50"
          >
            Ask About This Region
            <ArrowUpRight className="h-4 w-4" />
          </button>
        </div>
      </div>
    </section>
  );
}
