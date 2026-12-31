"""
Analysis Agent for Days 11–16 Multi-Agent LangGraph Orchestration.

Synthesizes strictly grounded clinical findings from `retrieved_documents` via GroqLLM
using Day 16 strict Pydantic v2 `StructuredMedicalResponse` JSON contracts, bounded
repair retries (`max_retries=2`), and deterministic grounded fallbacks—or short-circuits
with 0 LLM calls when `retrieved_documents` is empty or `evidence_sufficient` is False.
"""
from __future__ import annotations

import json
import time
from typing import Any, Dict, List

from llm.groq_llm import inference_profile_for_tier
from orchestration.contracts import build_envelope, verify_grounded_evidence
from orchestration.state import MedicalAgentState
from orchestration.structured_output import (
    build_abstention_structured_output,
    build_citations_from_docs,
    build_deterministic_fallback,
    parse_and_validate_clinical_output,
    render_structured_summary,
)
from rag.prompt import build_context_block
from security.adversarial_guard import check_output_safety, sanitize_retrieved_documents


ANALYSIS_PROMPT_TEMPLATE = (
    "You are a Clinical Evidence Analysis Agent.\n"
    "Analyze the verified context passages below and respond with ONLY a single valid JSON object "
    "matching this exact schema (no markdown commentary outside the JSON, no extra keys):\n"
    "{{\n"
    '  "status": "ok" | "conflict_flagged",\n'
    '  "patient_ids": ["SYN-001"],\n'
    '  "summary": "Concise grounded narrative citing patient IDs and exact values.",\n'
    '  "findings": [\n'
    '    {{"metric_or_topic": "HbA1c", "value": "6.0", "unit": "%", "patient_id": "SYN-001", "status": "supported", "confidence": 0.92}}\n'
    "  ],\n"
    '  "citations": {citations_hint},\n'
    '  "missing_evidence": [],\n'
    '  "conflicts": [],\n'
    '  "confidence": 0.92,\n'
    '  "requires_human_review": false\n'
    "}}\n\n"
    "Strict Grounding Rules:\n"
    "1. Preserve exact numerical measurements, units, and reference intervals verbatim.\n"
    "2. Include ONLY patient IDs from Authorized Patient Scope: {patient_scope}.\n"
    "3. Highlight missing measurements in `missing_evidence`; NEVER invent unverified diagnoses (e.g., diabetes for SYN-001) or missing tests (e.g., angiography, smoking).\n"
    "4. Keep each CitationRecord anchored to the provided `citations` metadata.\n\n"
    "=== AUTHORIZED PATIENT SCOPE ===\n"
    "{patient_scope}\n\n"
    "=== VERIFIED EVIDENCE ===\n"
    "{context}\n\n"
    "=== QUESTION ===\n"
    "{question}\n\n"
    "=== JSON RESPONSE ==="
)

REPAIR_PROMPT_TEMPLATE = (
    "Your previous JSON output failed strict schema or patient-ACL validation.\n"
    "Fix ALL listed errors using ONLY the Verified Evidence Excerpt below and output ONLY the corrected valid JSON object (no prose).\n\n"
    "Validation Errors:\n{errors_json}\n\n"
    "Required Allowed Patient IDs: {patient_scope}\n"
    "Valid Citation Objects To Use:\n{citations_hint}\n\n"
    "Verified Evidence Excerpt:\n{evidence_context}\n\n"
    "Previous Invalid Output:\n{bad_output}\n\n"
    "=== CORRECTED JSON RESPONSE ==="
)


class AnalysisAgent:
    """Specialized Evidence Synthesis & Structured Clinical Analysis node."""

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

        corr_id = state.get("correlation_id") or None
        auth_scope = list(state.get("authorized_patient_ids") or [])
        val_rep = state.get("validation_report") or {}

        # 1. Clean short-circuit when evidence is missing or insufficient (0 LLM calls, zero fabrication)
        if not docs or not evidence_sufficient:
            abst_struct = build_abstention_structured_output(
                reason=str(val_rep.get("reason") or "Insufficient or undocumented evidence."),
                missing_evidence=[str(val_rep.get("reason") or "Required clinical evidence not documented.")],
                patient_ids=authorized_pids,
                retrieved_documents=docs,
                authorized_patient_ids=auth_scope,
                access_denied=bool(state.get("access_denied", False)),
            )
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
                "output_summary": "Skipped LLM generation; emitted short_circuit_abstention schema.",
            })
            ana_env, ana_viols = build_envelope(
                agent_name="AnalysisAgent",
                task_id="clinical_analysis",
                status="abstained",
                result={"short_circuited": True, "parse_mode": "short_circuit_abstention", "analysis_chars": 0},
                evidence=[],
                errors=[],
                confidence=0.0,
                correlation_id=corr_id,
                authorized_patient_ids=auth_scope,
            )
            return {
                "analysis": "",
                "structured_output": abst_struct,
                "output_validation_errors": [],
                "agent_messages": [ana_env] if ana_env else [],
                "contract_violations": ana_viols,
                "agent_trace": trace,
                "errors": errors,
                "steps_executed": steps,
            }

        safe_docs, sanitize_audit = sanitize_retrieved_documents(docs)
        context_block = build_context_block(safe_docs)
        conflicts = list(state.get("conflicts_detected") or [])
        if conflicts:
            conflict_notes = "\n".join(f"- {c.get('summary', '')}" for c in conflicts)
            context_block += (
                "\n\n=== DETECTED SOURCE CONFLICTS (PREFER STRUCTURED CITED LAB REPORT & SET conflict_flagged) ===\n"
                + conflict_notes
            )

        scope_list = authorized_pids or auth_scope
        scope_str = ", ".join(scope_list) if scope_list else "Corpus-wide verified records"
        cits_hint = build_citations_from_docs(docs, authorized_patient_ids=auth_scope, limit=6)
        cits_hint_json = json.dumps(cits_hint, ensure_ascii=False)
        prompt = ANALYSIS_PROMPT_TEMPLATE.format(
            patient_scope=scope_str,
            citations_hint=cits_hint_json,
            context=context_block,
            question=question,
        )

        llm_calls = 0
        prompt_tokens = 0
        completion_tokens = 0
        tokens_used = 0
        output_val_errors: List[Dict[str, Any]] = []
        base_conf = float(val_rep.get("adjusted_confidence", val_rep.get("top_score", 0.9)) or 0.9)
        if state.get("node_errors"):
            base_conf = max(0.1, round(base_conf * 0.85, 4))
        req_hitl = bool(state.get("require_human_review", False) or conflicts)

        llm_available = getattr(self.pipeline, "llm", None) is not None
        raw_llm_text = ""
        llm_failed = False
        t_gen0 = time.perf_counter()

        if llm_available:
            try:
                synth_cfg = inference_profile_for_tier("synthesis", max_tokens=1024)
                raw_llm_text = self.pipeline.generate(prompt, inference_config=synth_cfg)
                llm_calls += 1
                usage = getattr(self.pipeline.llm, "last_usage", None) or {}
                in_t = int(usage.get("prompt_tokens") or max(1, len(prompt) // 4))
                out_t = int(usage.get("completion_tokens") or max(1, len(raw_llm_text) // 4))
                prompt_tokens += in_t
                completion_tokens += out_t
                tokens_used += int(usage.get("total_tokens") or (in_t + out_t))
            except Exception as exc:
                llm_failed = True
                errors.append(f"AnalysisAgent LLM fallback: {type(exc).__name__}: {exc}")
                output_val_errors.append({
                    "attempt": 0,
                    "error_type": "llm_unreachable",
                    "message": f"{type(exc).__name__}: {exc}",
                })
        llm_gen_ms = round((time.perf_counter() - t_gen0) * 1000.0, 2)

        def _repair_call(bad_output: str, errs: List[Dict[str, Any]]) -> str:
            nonlocal llm_calls, prompt_tokens, completion_tokens, tokens_used
            r_prompt = REPAIR_PROMPT_TEMPLATE.format(
                errors_json=json.dumps(errs, ensure_ascii=False),
                patient_scope=scope_str,
                citations_hint=cits_hint_json,
                evidence_context=context_block[:1600],
                bad_output=(bad_output or "")[:1500],
            )
            repair_cfg = inference_profile_for_tier("fast", max_tokens=768)
            repaired = self.pipeline.generate(r_prompt, inference_config=repair_cfg)
            llm_calls += 1
            usage = getattr(self.pipeline.llm, "last_usage", None) or {}
            in_t = int(usage.get("prompt_tokens") or max(1, len(r_prompt) // 4))
            out_t = int(usage.get("completion_tokens") or max(1, len(repaired) // 4))
            prompt_tokens += in_t
            completion_tokens += out_t
            tokens_used += int(usage.get("total_tokens") or (in_t + out_t))
            return repaired

        t_val0 = time.perf_counter()
        if not llm_available or llm_failed:
            struct_out = build_deterministic_fallback(
                expected_patient_ids=scope_list,
                authorized_patient_ids=auth_scope,
                retrieved_documents=docs,
                conflicts=conflicts,
                base_confidence=min(base_conf, 0.72),
                requires_human_review=req_hitl,
                repair_attempts=0,
            )
            status = "analyzed_deterministic_fallback"
        else:
            parsed = parse_and_validate_clinical_output(
                raw_llm_text,
                expected_patient_ids=scope_list,
                authorized_patient_ids=auth_scope,
                retrieved_documents=docs,
                conflicts=conflicts,
                llm_repair_fn=_repair_call,
                max_retries=2,
                base_confidence=base_conf,
                requires_human_review=req_hitl,
            )
            struct_out = parsed["structured_output"]
            output_val_errors.extend(parsed.get("validation_errors") or [])
            status = f"analyzed_{struct_out.get('parse_mode', 'llm_structured')}"
        validation_ms = round((time.perf_counter() - t_val0) * 1000.0, 2)

        analysis = render_structured_summary(struct_out)
        grounding = verify_grounded_evidence(
            docs,
            structured_output=struct_out,
            authorized_patient_ids=auth_scope if auth_scope else None,
        )
        if not grounding.get("verified", True) and grounding.get("mismatches"):
            output_val_errors.append({
                "attempt": "grounding_check",
                "error_type": "numeric_or_provenance_mismatch",
                "mismatches": grounding["mismatches"],
            })
            struct_out["confidence"] = round(min(float(struct_out.get("confidence", 0.5)), 0.45), 4)
        safe_analysis, out_audit = check_output_safety(
            analysis,
            authorized_patient_ids=auth_scope if auth_scope else None,
        )
        if not out_audit.get("safe", True):
            analysis = safe_analysis
            struct_out["summary"] = safe_analysis
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        trace.append({
            "step": steps,
            "agent_name": "Analysis Agent",
            "node": "analyze",
            "status": status,
            "latency_ms": latency_ms,
            "llm_generation_ms": llm_gen_ms,
            "output_validation_ms": validation_ms,
            "llm_calls": llm_calls,
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "tokens_used": tokens_used,
            "indirect_injections_sanitized": sanitize_audit.get("injections_neutralized", 0),
            "output_safety_flags": out_audit.get("flags", []),
            "input_summary": f"docs={len(docs)}, scope={scope_str}",
            "output_summary": (
                f"parse_mode={struct_out.get('parse_mode')}, repairs={struct_out.get('repair_attempts')}, "
                f"findings={len(struct_out.get('findings') or [])} | " + analysis.replace("\n", " ")[:100]
            ),
        })

        ana_status = "partial" if (conflicts or state.get("node_errors") or struct_out.get("parse_mode") == "deterministic_fallback") else "ok"
        ana_env, ana_viols = build_envelope(
            agent_name="AnalysisAgent",
            task_id="clinical_analysis",
            status=ana_status,  # type: ignore[arg-type]
            result={
                "analysis_chars": len(analysis),
                "llm_calls": llm_calls,
                "tokens_used": tokens_used,
                "conflict_aware": bool(conflicts),
                "parse_mode": struct_out.get("parse_mode"),
                "repair_attempts": struct_out.get("repair_attempts", 0),
                "findings_count": len(struct_out.get("findings") or []),
                "indirect_injections_sanitized": sanitize_audit.get("injections_neutralized", 0),
            },
            evidence=docs,
            errors=[{"message": e} for e in errors] if llm_failed else [],
            confidence=float(struct_out.get("confidence", base_conf)),
            correlation_id=corr_id,
            authorized_patient_ids=auth_scope,
        )

        return {
            "analysis": analysis,
            "structured_output": struct_out,
            "output_validation_errors": output_val_errors,
            "agent_messages": [ana_env] if ana_env else [],
            "contract_violations": ana_viols,
            "agent_trace": trace,
            "errors": errors,
            "steps_executed": steps,
        }
