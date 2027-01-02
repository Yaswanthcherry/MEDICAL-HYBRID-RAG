import { ResolvedModeId, RetrievalModeId, SamplePatient } from "./types";

export interface ModeDefinition {
  id: RetrievalModeId;
  label: string;
  shortDesc: string;
  backendParams?: {
    mode: string;
    use_rewriter: boolean;
    use_reranker: boolean;
    min_relevance_threshold?: number;
    multi_agent_rag: boolean;
    parallel_graph: boolean;
    require_human_review?: boolean;
  };
}

export const RETRIEVAL_MODES: ModeDefinition[] = [
  {
    id: "auto",
    label: "Auto (Smart Select)",
    shortDesc: "Automatically picks the best search strategy for your question.",
  },
  {
    id: "fast",
    label: "Fast Lookup",
    shortDesc: "Quick single-fact search for exact lab values, dates, or medications.",
    backendParams: {
      mode: "hybrid_rrf",
      use_rewriter: false,
      use_reranker: false,
      multi_agent_rag: false,
      parallel_graph: false,
    },
  },
  {
    id: "deep_dive",
    label: "Clinical Deep Dive",
    shortDesc: "Expands medical terminology for nuanced comparisons and clinical guidelines.",
    backendParams: {
      mode: "hybrid_rrf_rerank",
      use_rewriter: true,
      use_reranker: true,
      multi_agent_rag: false,
      parallel_graph: false,
    },
  },
  {
    id: "evidence_checked",
    label: "Evidence-Checked",
    shortDesc: "Strict patient-scoped citations, missing-info abstention, and clinician review gate.",
    backendParams: {
      mode: "hybrid_rrf_rerank",
      use_rewriter: false,
      use_reranker: true,
      min_relevance_threshold: 0.35,
      multi_agent_rag: true,
      parallel_graph: true,
    },
  },
];

export function resolveAdaptiveMode(
  selected: RetrievalModeId,
  question: string,
  patientScopeId: string | null,
  isClinicianView: boolean
): {
  modeUsed: ResolvedModeId;
  label: string;
  reason: string;
  params: NonNullable<ModeDefinition["backendParams"]>;
} {
  const byId = (id: ResolvedModeId) => {
    const def = RETRIEVAL_MODES.find((m) => m.id === id)!;
    return { id, label: def.label, params: def.backendParams! };
  };

  if (selected !== "auto") {
    const picked = byId(selected);
    return {
      modeUsed: picked.id,
      label: picked.label,
      reason: `Selected manually (${picked.label})`,
      params: picked.params,
    };
  }

  const low = question.toLowerCase();
  const hasStrictSignals =
    Boolean(patientScopeId) ||
    /\b(syn-\d{3}|confirmed|diagnosis|angiography|smoking|missing|documented|evidence|review|export)\b/i.test(
      low
    ) ||
    isClinicianView;

  const hasComparisonOrGuidelineSignals =
    /\b(compare|versus|vs\.?|difference|guideline|management|protocol|egfr|metformin|asthma|copd|why|explain|how)\b/i.test(
      low
    );

  if (hasStrictSignals && !hasComparisonOrGuidelineSignals) {
    const picked = byId("evidence_checked");
    return {
      modeUsed: picked.id,
      label: picked.label,
      reason: "Patient-specific or verification question detected",
      params: picked.params,
    };
  }

  if (hasComparisonOrGuidelineSignals) {
    const picked = byId("deep_dive");
    return {
      modeUsed: picked.id,
      label: picked.label,
      reason: "Guideline or multi-factor clinical comparison detected",
      params: picked.params,
    };
  }

  const picked = byId("fast");
  return {
    modeUsed: picked.id,
    label: picked.label,
    reason: "Direct factual lookup detected",
    params: picked.params,
  };
}

export const SAMPLE_PATIENTS: SamplePatient[] = [
  {
    id: "SYN-001",
    name: "Aarav Mehta",
    specialty: "Preventive Health",
    summary: "46M • Annual checkup, HbA1c 6.0%, fasting glucose, lipid panel & eGFR.",
    suggestedPrompts: [
      "What is SYN-001's HbA1c and fasting glucose?",
      "Summarize SYN-001's cholesterol and kidney tests in plain language.",
    ],
    abstentionPrompt: "Does SYN-001 have confirmed diabetes?",
  },
  {
    id: "SYN-002",
    name: "Nila Raman",
    specialty: "Cardiology Outpatient",
    summary: "59F • Exertional chest tightness, LVEF 58%, ECG, Troponin I & Atorvastatin.",
    suggestedPrompts: [
      "What is SYN-002's heart pumping percentage (LVEF) and troponin result?",
      "Which current medication and dose is documented for SYN-002?",
    ],
    abstentionPrompt: "What was SYN-002's coronary angiography result?",
  },
  {
    id: "SYN-003",
    name: "Dev Iyer",
    specialty: "Respiratory Admission",
    summary: "34M • Pneumonia admission, SpO2 94%, Haemophilus influenzae & discharge meds.",
    suggestedPrompts: [
      "Which bacteria was found in SYN-003's sputum culture?",
      "What discharge medications were listed for SYN-003?",
    ],
    abstentionPrompt: "What is SYN-003's smoking history?",
  },
];

export const GUIDELINE_PROMPTS = [
  {
    title: "Metformin & eGFR Safety",
    question: "What are the Type 2 Diabetes guideline recommendations for Metformin based on eGFR kidney function?",
  },
  {
    title: "Asthma vs. COPD Care",
    question: "Compare key differences in Asthma vs COPD management and inhaler strategies in the clinical guidelines.",
  },
];
