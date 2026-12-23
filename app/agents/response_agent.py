"""
Response Agent for Day 11 & Day 12 Multi-Agent LangGraph Orchestration.

Validates final evidence sufficiency and grounded analysis before returning `final_answer`,
handles access-control denials, and appends assistant response messages cleanly to state.
"""
from __future__ import annotations

import time
from typing import Any, Dict

from langchain_core.messages import AIMessage

from orchestration.contracts import CoordinationLedger, build_envelope
from orchestration.state import MedicalAgentState
from orchestration.structured_output import build_abstention_structured_output
from schemas.clinical_output import StructuredMedicalResponse

ABSTENTION_MESSAGE = "Insufficient evidence found to answer this question."
ACCESS_DENIED_MESSAGE = (
    "Access denied: this question references a patient record outside the "
    "authorized patient scope for the current session."
)


class ResponseAgent:
    """Final validation and safe-response formatting node."""

    def __call__(self, state: MedicalAgentState) -> Dict[str, Any]:
        t0 = time.perf_counter()
        access_denied = bool(state.get("access_denied", False))
        evidence_sufficient = bool(state.get("evidence_sufficient", False))
        analysis = (state.get("analysis") or "").strip()
        trace = list(state.get("agent_trace", []))
        steps = int(state.get("steps_executed", 3)) + 1

        conflicts = list(state.get("conflicts_detected") or [])
        val_rep = state.get("validation_report") or {}
        node_errors = list(state.get("node_errors") or [])
        struct_out = dict(state.get("structured_output") or {}) if state.get("structured_output") else None
        auth_scope = list(state.get("authorized_patient_ids") or [])
        docs = list(state.get("retrieved_documents") or [])

        if access_denied:
            final_answer = ACCESS_DENIED_MESSAGE
            status = "access_denied"
            updated_sufficient = False
            struct_out = build_abstention_structured_output(
                reason="Unauthorized patient scope.",
                patient_ids=list(state.get("patient_ids") or []),
                authorized_patient_ids=auth_scope,
                access_denied=True,
            )
        elif not evidence_sufficient or not analysis:
            final_answer = ABSTENTION_MESSAGE
            status = "abstained"
            updated_sufficient = False
            if not struct_out or struct_out.get("status") not in ("abstained", "access_denied"):
                struct_out = build_abstention_structured_output(
                    reason=str(val_rep.get("reason") or "Insufficient grounded clinical evidence."),
                    patient_ids=list(state.get("patient_ids") or []),
                    retrieved_documents=docs,
                    authorized_patient_ids=auth_scope,
                    access_denied=False,
                )
        else:
            final_answer = analysis
            warning_txt = str(val_rep.get("conflict_warning") or "").strip()
            if conflicts and warning_txt and "Source Conflict Flagged" not in final_answer:
                final_answer = f"{final_answer}\n\n{warning_txt}"
            status = "answered_conflict_flagged" if conflicts else ("answered_degraded_partial" if node_errors else "answered")
            updated_sufficient = True

        ledger_summary = CoordinationLedger.summarize(
            envelopes=list(state.get("agent_messages") or []),
            node_errors=node_errors,
            conflicts_detected=conflicts,
            contract_violations=list(state.get("contract_violations") or []),
            evidence_sufficient=updated_sufficient,
            access_denied=access_denied,
        )
        coord_status = ledger_summary["coordination_status"]
        eff_conf = float(ledger_summary["effective_confidence"])

        if struct_out is not None and updated_sufficient:
            struct_out["confidence"] = round(min(float(struct_out.get("confidence", eff_conf)), eff_conf) if conflicts else max(float(struct_out.get("confidence", eff_conf)), eff_conf), 4)
            if conflicts:
                struct_out["status"] = "conflict_flagged"
                struct_out["conflicts"] = conflicts
                struct_out["requires_human_review"] = True
            elif state.get("require_human_review"):
                struct_out["requires_human_review"] = True
            # Re-validate to ensure final response matches strict schema
            struct_out = StructuredMedicalResponse.model_validate(struct_out).model_dump()

        rsp_env_status = (
            "abstained"
            if not updated_sufficient
            else ("partial" if coord_status in ("degraded_partial", "conflict_flagged") else "ok")
        )
        rsp_env, rsp_viols = build_envelope(
            agent_name="ResponseAgent",
            task_id="final_response",
            status=rsp_env_status,  # type: ignore[arg-type]
            result={
                "coordination_status": coord_status,
                "evidence_sufficient": updated_sufficient,
                "conflict_count": len(conflicts),
                "answer_chars": len(final_answer),
                "parse_mode": struct_out.get("parse_mode") if struct_out else None,
            },
            evidence=docs,
            errors=node_errors,
            confidence=0.0 if access_denied else eff_conf,
            correlation_id=state.get("correlation_id"),
            authorized_patient_ids=auth_scope,
        )

        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        trace.append({
            "step": steps,
            "agent_name": "Response Agent",
            "node": "respond",
            "status": status,
            "latency_ms": latency_ms,
            "llm_calls": 0,
            "tokens_used": 0,
            "input_summary": f"evidence_sufficient={evidence_sufficient}, coord={coord_status}, conf={eff_conf:.2f}",
            "output_summary": final_answer.replace("\n", " ")[:140],
        })

        return {
            "messages": [AIMessage(content=final_answer)],
            "final_answer": final_answer,
            "structured_output": struct_out,
            "evidence_sufficient": updated_sufficient,
            "coordination_status": coord_status,
            "agent_messages": [rsp_env] if rsp_env else [],
            "contract_violations": rsp_viols,
            "agent_trace": trace,
            "steps_executed": steps,
        }
