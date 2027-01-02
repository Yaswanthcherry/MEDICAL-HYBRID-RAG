export type ViewMode = "patient" | "clinician";

export type RetrievalModeId = "auto" | "fast" | "deep_dive" | "evidence_checked";

export type ResolvedModeId = "fast" | "deep_dive" | "evidence_checked";

export type OrganSystemId = "heart" | "lungs" | "metabolic" | "renal";

export type SeverityLevel = "normal" | "borderline" | "attention" | "undocumented";

export interface VitalMiniMetric {
  id: string;
  label: string;
  value: string;
  unit?: string;
  reference: string;
  severity: SeverityLevel;
  progressPct: number;
  sparkline: number[];
}

export interface OrganNodeFinding {
  organ: OrganSystemId;
  title: string;
  severity: SeverityLevel;
  severityLabel: string;
  statusPct: number;
  headlineMetric: string;
  documentedFindings: string[];
  missingOrNotDocumented: string[];
  recommendedCheckups: string;
  patientGuidance: string;
}

export interface PatientHealthProfile {
  profileId: string;
  greetingName: string;
  title: string;
  subtitle: string;
  overallLevel: SeverityLevel;
  overallSummary: string;
  isUploadedNote?: boolean;
  vitalsMiniCards: VitalMiniMetric[];
  medications: string[];
  checkupsChecklist: string[];
  organs: Record<OrganSystemId, OrganNodeFinding>;
}

export interface SamplePatient {
  id: string;
  name: string;
  summary: string;
  specialty: string;
  suggestedPrompts: string[];
  abstentionPrompt: string;
}

export interface CitationItem {
  chunk_id?: string | null;
  source?: string | null;
  document_id?: string | null;
  section?: string | null;
  relevance_score?: number | null;
  text?: string | null;
}

export interface ClinicalFindingItem {
  metric_or_topic: string;
  value: string;
  unit?: string | null;
  patient_id?: string | null;
  status: "supported" | "conflicted" | "unverified";
  confidence?: number;
}

export interface StructuredOutputData {
  status?: "ok" | "abstained" | "conflict_flagged" | "access_denied";
  patient_ids?: string[];
  summary?: string;
  findings?: ClinicalFindingItem[];
  citations?: Array<{
    report_id: string;
    section: string;
    source_type: string;
    excerpt_hash: string;
  }>;
  missing_evidence?: string[];
  conflicts?: Array<Record<string, unknown>>;
  confidence?: number;
  requires_human_review?: boolean;
  disclaimer?: string;
  parse_mode?: string;
}

export interface QueryResultPayload {
  answer: string;
  citations: CitationItem[];
  thread_id: string;
  approval_status: string;
  pending_review: boolean;
  reviewed_summary: string;
  structured_output?: StructuredOutputData | null;
  security_guard?: {
    blocked?: boolean;
    risk_category?: string;
    reason?: string;
  } | null;
  latency_ms?: {
    retrieval_ms?: number;
    rerank_ms?: number;
    llm_ms?: number;
    total_ms?: number;
  };
  cache_hit?: boolean;
}

export interface FriendlyApiError {
  kind: "cold_start" | "rate_limit" | "scope_block" | "hitl_confirm" | "empty_index" | "generic";
  statusCode: number;
  title: string;
  message: string;
  actionLabel?: string;
}

export interface ChatTurn {
  id: string;
  question: string;
  viewMode: ViewMode;
  selectedMode: RetrievalModeId;
  modeUsed: ResolvedModeId;
  modeLabel: string;
  modeReason: string;
  patientScopeId: string | null;
  answer: string;
  citations: CitationItem[];
  structuredOutput?: StructuredOutputData | null;
  threadId: string;
  approvalStatus: string;
  pendingReview: boolean;
  reviewedSummary: string;
  totalLatencyMs: number;
  isStreaming?: boolean;
  streamStage?: "searching" | "streaming" | "complete" | "stopped" | "fallback";
  ttftMs?: number;
  tokensPerSec?: number;
  feedbackSubmitted?: "helpful" | "not_helpful" | null;
  exportedReport?: {
    status: string;
    reviewed_summary: string;
    disclaimer?: string;
  } | null;
}

export interface FeedbackSummary {
  total_feedback: number;
  helpful_count: number;
  not_helpful_count: number;
  helpfulness_pct: number;
  mode_usage: Record<string, number>;
  view_mode_counts: Record<string, number>;
  avg_latency_ms: number;
}
