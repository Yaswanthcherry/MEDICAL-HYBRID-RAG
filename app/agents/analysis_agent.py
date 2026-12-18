"""
Analysis Agent for Day 11 Multi-Agent LangGraph Orchestration.

Synthesizes strictly grounded clinical findings from `retrieved_documents` via GroqLLM,
preserving exact numeric values, units, and patient/report citations—or short-circuiting
with 0 LLM calls when `retrieved_documents` is empty or `evidence_sufficient` is False.
"""
from __future__ import annotations

import time
from typing import Any, Dict, List

from orchestration.contracts import build_envelope
from orchestration.state import MedicalAgentState
from rag.prompt import build_context_block


ANALYSIS_PROMPT_TEMPLATE = (
    "You are a Clinical Evidence Analysis Agent.\n"
    "Produce a concise, accurate clinical analysis answering the question using ONLY the verified "
    "context passages below.\n\n"
    "Strict Grounding Rules:\n"
    "1. Preserve exact numerical measurements, units, and laboratory reference ranges verbatim.\n"
    "2. Always cite patient/record IDs (e.g., SYN-001, SYN-002, SYN-003) and chunk numbers [1], [2].\n"
    "3. Explicitly highlight any missing measurements or limitations if only partial details exist.\n"
    "4. NEVER invent unverified diagnoses (for example, do not state a patient has diabetes if the report says no diagnosis is established).\n"
    "5. If the evidence does not contain the requested fact, respond clearly that the information is not documented.\n\n"
    "=== AUTHORIZED PATIENT SCOPE ===\n"
    "{patient_scope}\n\n"
    "=== VERIFIED EVIDENCE ===\n"
    "{context}\n\n"
    "=== QUESTION ===\n"
    "{question}\n\n"
    "=== CLINICAL ANALYSIS ==="
)


class AnalysisAgent:
    """Specialized Evidence Synthesis & Clinical Analysis node."""

    def __init__(self, pipeline):
        self.pipeline = pipeline

    def __call__(self, state: MedicalAgentState) -> Dict[str, Any]:
        t0 = time.perf_counter()
        docs = state.get("retrieved_documents") or []
        evidence_sufficient = bool(state.get("evidence_sufficient", False))
        question = state.get("question", "")
        authorized_pids = state.get("patient_ids") or []
        errors = list(state.get("errors", []))
        trace = list(state.get("agent_trace", []))
        steps = int(state.get("steps_executed", 2)) + 1

        # Clean short-circuit when evidence is missing or insufficient (0 LLM calls, zero hallucination)
        corr_id = state.get("correlation_id") or None
        auth_scope = list(state.get("authorized_patient_ids") or [])
        if not docs or not evidence_sufficient:
            latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            trace.append({
                "step": steps,
                "agent_name": "Analysis Agent",
                "node": "analyze",
                "status": "short_circuited_insufficient_evidence",
                "latency_ms": latency_ms,
                "llm_calls": 0,
                "tokens_used": 0,
                "input_summary": f"docs={len(docs)}, evidence_sufficient={evidence_sufficient}",
                "output_summary": "Skipped LLM generation due to insufficient/undocumented evidence.",
            })
            ana_env, ana_viols = build_envelope(
                agent_name="AnalysisAgent",
                task_id="clinical_analysis",
                status="abstained",
                result={"short_circuited": True, "analysis_chars": 0},
                evidence=[],
                errors=[],
                confidence=0.0,
                correlation_id=corr_id,
                authorized_patient_ids=auth_scope,
            )
            return {
                "analysis": "",
                "agent_messages": [ana_env] if ana_env else [],
                "contract_violations": ana_viols,
                "agent_trace": trace,
                "errors": errors,
                "steps_executed": steps,
            }

        context_block = build_context_block(docs)
        conflicts = list(state.get("conflicts_detected") or [])
        if conflicts:
            conflict_notes = "\n".join(f"- {c.get('summary', '')}" for c in conflicts)
            context_block += (
                "\n\n=== DETECTED SOURCE CONFLICTS (PREFER STRUCTURED CITED LAB REPORT & DO NOT GUESS) ===\n"
                + conflict_notes
            )
        scope_str = ", ".join(authorized_pids) if authorized_pids else "Corpus-wide verified records"
        prompt = ANALYSIS_PROMPT_TEMPLATE.format(
            patient_scope=scope_str,
            context=context_block,
            question=question,
        )

        llm_calls = 0
        tokens_used = 0
        analysis = ""
        status = "analyzed"

        if getattr(self.pipeline, "llm", None) is None:
            analysis = "[LLM not configured] Grounded evidence preview:\n\n" + context_block[:500]
            status = "llm_unconfigured"
        else:
            try:
                analysis = self.pipeline.generate(prompt)
                llm_calls = 1
                usage = getattr(self.pipeline.llm, "last_usage", None) or {}
                tokens_used = int(usage.get("total_tokens") or 0)
                if tokens_used <= 0:
                    tokens_used = max(1, (len(prompt) + len(analysis)) // 4)
            except Exception as exc:
                errors.append(f"AnalysisAgent error: {type(exc).__name__}: {exc}")
                analysis = ""
                status = "error"

        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        trace.append({
            "step": steps,
            "agent_name": "Analysis Agent",
            "node": "analyze",
            "status": status,
            "latency_ms": latency_ms,
            "llm_calls": llm_calls,
            "tokens_used": tokens_used,
            "input_summary": f"docs={len(docs)}, scope={scope_str}",
            "output_summary": (analysis or "empty").replace("\n", " ")[:140],
        })

        val_rep = state.get("validation_report") or {}
        base_conf = float(val_rep.get("adjusted_confidence", val_rep.get("top_score", 0.9)) or 0.9)
        if state.get("node_errors"):
            base_conf = max(0.1, round(base_conf * 0.85, 4))
        ana_status = "failed" if status == "error" else ("partial" if (conflicts or state.get("node_errors")) else "ok")
        ana_env, ana_viols = build_envelope(
            agent_name="AnalysisAgent",
            task_id="clinical_analysis",
            status=ana_status,  # type: ignore[arg-type]
            result={
                "analysis_chars": len(analysis),
                "llm_calls": llm_calls,
                "tokens_used": tokens_used,
                "conflict_aware": bool(conflicts),
            },
            evidence=docs,
            errors=[{"message": e} for e in errors] if status == "error" else [],
            confidence=0.0 if status == "error" else min(1.0, max(0.0, base_conf)),
            correlation_id=corr_id,
            authorized_patient_ids=auth_scope,
        )

        return {
            "analysis": analysis,
            "agent_messages": [ana_env] if ana_env else [],
            "contract_violations": ana_viols,
            "agent_trace": trace,
            "errors": errors,
            "steps_executed": steps,
        }
