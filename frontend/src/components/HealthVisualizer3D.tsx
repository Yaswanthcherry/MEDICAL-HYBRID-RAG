"use client";

import React, { useState } from "react";
import { Minus, Plus, RotateCcw } from "lucide-react";
import { ORGAN_METADATA } from "@/lib/healthData";
import { OrganNodeFinding, OrganSystemId, SeverityLevel } from "@/lib/types";

interface HealthVisualizer3DProps {
  organs: Record<OrganSystemId, OrganNodeFinding>;
  selectedOrgan: OrganSystemId;
  onSelectOrgan: (organ: OrganSystemId) => void;
}

const PIN_COLOR: Record<SeverityLevel, { stroke: string; fill: string; soft: string }> = {
  normal: {
    stroke: "#10B981",
    fill: "#10B981",
    soft: "rgba(16, 185, 129, 0.18)",
  },
  borderline: {
    stroke: "#F59E0B",
    fill: "#F59E0B",
    soft: "rgba(245, 158, 11, 0.20)",
  },
  attention: {
    stroke: "#E11D48",
    fill: "#E11D48",
    soft: "rgba(225, 29, 72, 0.20)",
  },
  undocumented: {
    stroke: "#64748B",
    fill: "#94A3B8",
    soft: "rgba(148, 163, 184, 0.16)",
  },
};

const ORGAN_PIN_POS: Record<
  OrganSystemId,
  { cx: number; cy: number; labelX: number; labelY: number; align: "left" | "right" }
> = {
  lungs: { cx: 144, cy: 158, labelX: 46, labelY: 136, align: "left" },
  heart: { cx: 196, cy: 170, labelX: 298, labelY: 144, align: "right" },
  metabolic: { cx: 152, cy: 232, labelX: 48, labelY: 232, align: "left" },
  renal: { cx: 214, cy: 260, labelX: 298, labelY: 264, align: "right" },
};

export default function HealthVisualizer3D({
  organs,
  selectedOrgan,
  onSelectOrgan,
}: HealthVisualizer3DProps) {
  const [zoom, setZoom] = useState<number>(1);
  const [focusShift, setFocusShift] = useState<{ x: number; y: number }>({ x: 0, y: 0 });

  function handlePinClick(organ: OrganSystemId) {
    onSelectOrgan(organ);
    if (zoom > 1.05) {
      const p = ORGAN_PIN_POS[organ];
      setFocusShift({
        x: Math.max(-28, Math.min(28, (180 - p.cx) * 0.25)),
        y: Math.max(-36, Math.min(36, (195 - p.cy) * 0.25)),
      });
    }
  }

  function handleZoomIn() {
    setZoom((z) => Math.min(1.45, Number((z + 0.15).toFixed(2))));
  }

  function handleZoomOut() {
    setZoom((z) => {
      const next = Math.max(0.9, Number((z - 0.15).toFixed(2)));
      if (next <= 1.05) setFocusShift({ x: 0, y: 0 });
      return next;
    });
  }

  function handleReset() {
    setZoom(1);
    setFocusShift({ x: 0, y: 0 });
  }

  const lungCol = PIN_COLOR[organs.lungs.severity];
  const heartCol = PIN_COLOR[organs.heart.severity];
  const metCol = PIN_COLOR[organs.metabolic.severity];
  const renalCol = PIN_COLOR[organs.renal.severity];

  return (
    <div className="relative flex flex-col overflow-hidden rounded-3xl border border-slate-200 bg-white p-4 shadow-card">
      {/* Top Toolbar */}
      <div className="z-10 flex items-center justify-between gap-2">
        <span className="inline-flex items-center gap-1.5 rounded-full border border-blue-200 bg-blue-50 px-3 py-1 text-[11px] font-semibold text-blue-700">
          <span className="h-1.5 w-1.5 rounded-full bg-blue-600" />
          Interactive Anatomical Cutaway
        </span>

        {/* Zoom / Reset (- / Reset / +) Controls */}
        <div className="inline-flex items-center gap-1 rounded-full border border-slate-200 bg-slate-50 p-1">
          <button
            type="button"
            onClick={handleZoomOut}
            aria-label="Zoom out anatomy"
            className="flex h-6 w-6 items-center justify-center rounded-full text-slate-700 transition hover:bg-white"
          >
            <Minus className="h-3.5 w-3.5" />
          </button>
          <button
            type="button"
            onClick={handleReset}
            aria-label="Reset zoom"
            title="Reset zoom"
            className="flex h-6 items-center gap-1 rounded-full px-2 text-[11px] font-semibold text-slate-700 transition hover:bg-white"
          >
            <RotateCcw className="h-3 w-3 text-blue-600" />
            <span>{Math.round(zoom * 100)}%</span>
          </button>
          <button
            type="button"
            onClick={handleZoomIn}
            aria-label="Zoom in anatomy"
            className="flex h-6 w-6 items-center justify-center rounded-full text-slate-700 transition hover:bg-white"
          >
            <Plus className="h-3.5 w-3.5" />
          </button>
        </div>
      </div>

      {/* Layered Anatomical SVG Canvas */}
      <div className="relative my-3 flex h-[350px] w-full items-center justify-center overflow-hidden rounded-2xl border border-slate-200/80 bg-gradient-to-b from-slate-50 to-blue-50/60">
        <div
          aria-hidden="true"
          className="pointer-events-none absolute inset-0 opacity-35"
          style={{
            backgroundImage: "radial-gradient(#94A3B8 0.75px, transparent 0.75px)",
            backgroundSize: "18px 18px",
          }}
        />

        <svg
          viewBox="0 0 360 400"
          className="relative h-full w-full max-w-[380px] select-none transition-transform duration-300 ease-out"
          style={{
            transform: `translate(${focusShift.x}px, ${focusShift.y}px) scale(${zoom})`,
          }}
          role="img"
          aria-label="Layered anatomical cutaway showing Heart, Lungs, Metabolic, and Kidney status pins"
        >
          <defs>
            <linearGradient id="bodySilhouetteGrad" x1="0" y1="0" x2="0" y2="1">
              <stop offset="0%" stopColor="#DBEAFE" stopOpacity="0.95" />
              <stop offset="55%" stopColor="#BFDBFE" stopOpacity="0.85" />
              <stop offset="100%" stopColor="#93C5FD" stopOpacity="0.6" />
            </linearGradient>
            <linearGradient id="ribHighlight" x1="0" y1="0" x2="1" y2="0">
              <stop offset="0%" stopColor="#93C5FD" stopOpacity="0.2" />
              <stop offset="50%" stopColor="#2563EB" stopOpacity="0.32" />
              <stop offset="100%" stopColor="#93C5FD" stopOpacity="0.2" />
            </linearGradient>
            <radialGradient id="pedestalGlow" cx="50%" cy="50%" r="50%">
              <stop offset="0%" stopColor="#3B82F6" stopOpacity="0.24" />
              <stop offset="100%" stopColor="#3B82F6" stopOpacity="0" />
            </radialGradient>
          </defs>

          <ellipse cx="180" cy="366" rx="92" ry="16" fill="url(#pedestalGlow)" />
          <ellipse
            cx="180"
            cy="366"
            rx="78"
            ry="11"
            fill="none"
            stroke="#3B82F6"
            strokeOpacity="0.25"
            strokeDasharray="4 4"
          />

          <g>
            <path
              d="M180 22 C161 22 149 36 149 55 C149 71 159 85 168 89 L168 102 C148 106 116 112 104 128 C93 142 86 184 82 232 C81 241 96 244 100 232 C105 202 110 172 115 154 L120 218 C121 248 118 286 118 328 C118 342 135 348 158 348 L202 348 C225 348 242 342 242 328 C242 286 239 248 240 218 L245 154 C250 172 255 202 260 232 C264 244 279 241 278 232 C274 184 267 142 256 128 C244 112 212 106 192 102 L192 89 C201 85 211 71 211 55 C211 36 199 22 180 22 Z"
              fill="url(#bodySilhouetteGrad)"
              stroke="#2563EB"
              strokeOpacity="0.35"
              strokeWidth="1.5"
            />
            <path
              d="M132 118 Q158 114 180 120 Q202 114 228 118"
              fill="none"
              stroke="#2563EB"
              strokeOpacity="0.35"
              strokeWidth="1.4"
              strokeLinecap="round"
            />
            <line
              x1="180"
              y1="100"
              x2="180"
              y2="295"
              stroke="#2563EB"
              strokeOpacity="0.2"
              strokeWidth="1.2"
              strokeDasharray="3 4"
            />
            {[0, 1, 2, 3, 4].map((idx) => {
              const y = 132 + idx * 14;
              const spread = 38 + Math.sin((idx / 4) * Math.PI) * 14;
              return (
                <path
                  key={idx}
                  d={`M ${180 - spread} ${y} Q 180 ${y + 11} ${180 + spread} ${y}`}
                  fill="none"
                  stroke="url(#ribHighlight)"
                  strokeWidth="1.3"
                  strokeLinecap="round"
                />
              );
            })}
            <path
              d="M136 292 Q180 315 224 292"
              fill="none"
              stroke="#2563EB"
              strokeOpacity="0.24"
              strokeWidth="1.3"
            />
          </g>

          {/* Lungs */}
          <g
            onClick={() => handlePinClick("lungs")}
            className="cursor-pointer transition-opacity hover:opacity-100"
            opacity={selectedOrgan === "lungs" ? 1 : 0.84}
          >
            <path
              d="M170 128 C156 125 138 138 131 158 C126 172 128 190 138 194 C150 198 166 190 172 182 Z"
              fill={lungCol.soft}
              stroke={lungCol.stroke}
              strokeWidth={selectedOrgan === "lungs" ? "2.2" : "1.2"}
            />
            <path
              d="M190 128 C204 125 222 138 229 158 C234 172 232 190 222 194 C210 198 196 190 190 182 Z"
              fill={lungCol.soft}
              stroke={lungCol.stroke}
              strokeWidth={selectedOrgan === "lungs" ? "2.2" : "1.2"}
            />
            <path
              d="M180 105 L180 136 M180 136 L154 156 M180 136 L206 156"
              fill="none"
              stroke="#2563EB"
              strokeOpacity="0.45"
              strokeWidth="1.4"
              strokeLinecap="round"
            />
          </g>

          {/* Heart */}
          <g
            onClick={() => handlePinClick("heart")}
            className="cursor-pointer"
            opacity={selectedOrgan === "heart" ? 1 : 0.88}
          >
            <path
              d="M186 154 C194 148 206 152 208 164 C210 177 198 189 190 192 C182 189 175 177 177 166 C178 159 181 156 186 154 Z"
              fill={heartCol.soft}
              stroke={heartCol.stroke}
              strokeWidth={selectedOrgan === "heart" ? "2.2" : "1.4"}
            />
            <path
              d="M186 154 C185 144 194 141 197 148"
              fill="none"
              stroke={heartCol.stroke}
              strokeOpacity="0.7"
              strokeWidth="1.4"
              strokeLinecap="round"
            />
          </g>

          {/* Metabolic */}
          <g
            onClick={() => handlePinClick("metabolic")}
            className="cursor-pointer"
            opacity={selectedOrgan === "metabolic" ? 1 : 0.84}
          >
            <path
              d="M134 214 C146 206 174 206 184 214 C188 220 174 236 150 242 C136 245 128 230 134 214 Z"
              fill={metCol.soft}
              stroke={metCol.stroke}
              strokeWidth={selectedOrgan === "metabolic" ? "2.2" : "1.2"}
            />
            <path
              d="M164 232 C178 226 196 228 202 235 C196 243 174 244 164 232 Z"
              fill={metCol.soft}
              stroke={metCol.stroke}
              strokeOpacity="0.75"
              strokeWidth="1.1"
            />
          </g>

          {/* Kidneys */}
          <g
            onClick={() => handlePinClick("renal")}
            className="cursor-pointer"
            opacity={selectedOrgan === "renal" ? 1 : 0.85}
          >
            <ellipse
              cx="144"
              cy="262"
              rx="10"
              ry="15"
              transform="rotate(-12 144 262)"
              fill={renalCol.soft}
              stroke={renalCol.stroke}
              strokeWidth={selectedOrgan === "renal" ? "2.2" : "1.2"}
            />
            <ellipse
              cx="216"
              cy="262"
              rx="10"
              ry="15"
              transform="rotate(12 216 262)"
              fill={renalCol.soft}
              stroke={renalCol.stroke}
              strokeWidth={selectedOrgan === "renal" ? "2.2" : "1.2"}
            />
          </g>

          {/* Pulsing Pins & Callouts */}
          {(Object.keys(ORGAN_PIN_POS) as OrganSystemId[]).map((id) => {
            const pos = ORGAN_PIN_POS[id];
            const node = organs[id];
            const col = PIN_COLOR[node.severity];
            const isSel = selectedOrgan === id;

            return (
              <g
                key={id}
                onClick={() => handlePinClick(id)}
                className="cursor-pointer"
              >
                <line
                  x1={pos.cx}
                  y1={pos.cy}
                  x2={pos.labelX + (pos.align === "left" ? 42 : -42)}
                  y2={pos.labelY}
                  stroke={isSel ? col.stroke : "#94A3B8"}
                  strokeWidth={isSel ? "1.6" : "1"}
                  strokeDasharray={isSel ? undefined : "2 2"}
                />
                <circle
                  cx={pos.cx}
                  cy={pos.cy}
                  r={isSel ? 13 : 10}
                  fill={col.fill}
                  className="organ-pin-pulse"
                />
                <circle
                  cx={pos.cx}
                  cy={pos.cy}
                  r={isSel ? 7 : 5.5}
                  fill={col.fill}
                  stroke="#FFFFFF"
                  strokeWidth="2"
                />
                <g transform={`translate(${pos.labelX}, ${pos.labelY})`}>
                  <rect
                    x={-40}
                    y={-13}
                    width={80}
                    height={24}
                    rx={12}
                    fill={isSel ? "#0F172A" : "#FFFFFF"}
                    stroke={isSel ? "#0F172A" : "#CBD5E1"}
                    strokeWidth="1"
                  />
                  <text
                    x={0}
                    y={3}
                    textAnchor="middle"
                    fontSize="10.5"
                    fontWeight="600"
                    fill={isSel ? "#FFFFFF" : "#334155"}
                  >
                    {ORGAN_METADATA[id].shortLabel}
                  </text>
                </g>
              </g>
            );
          })}
        </svg>
      </div>

      {/* Bottom Legend */}
      <div className="flex flex-wrap items-center justify-between gap-2 px-1 text-[11px] text-slate-600">
        <div className="flex flex-wrap items-center gap-3">
          <span className="inline-flex items-center gap-1.5">
            <span className="h-2 w-2 rounded-full bg-emerald-500" />
            Normal
          </span>
          <span className="inline-flex items-center gap-1.5">
            <span className="h-2 w-2 rounded-full bg-amber-500" />
            Monitor
          </span>
          <span className="inline-flex items-center gap-1.5">
            <span className="h-2 w-2 rounded-full bg-rose-500" />
            Attention
          </span>
          <span className="inline-flex items-center gap-1.5">
            <span className="h-2 w-2 rounded-full bg-slate-400" />
            Not documented
          </span>
        </div>
        <span className="text-[10px] text-slate-400">Click any pin or bar</span>
      </div>
    </div>
  );
}
