"""
Human-in-the-Loop (HITL) Clinical Review Node (Day 12).

Uses LangGraph's `interrupt(...)` to pause graph execution before clinical export when
`require_human_review=True`, waiting for an explicit `Command(resume=...)` decision
(`"approved"` or `"rejected"`). Never auto-approves or fabricates missing conclusions.
"""
from __future__ import annotations

import time
from typing import Any, Dict, List

from langgraph.types import interrupt

from orchestration.contracts import build_envelope
from orchestration.state import MedicalAgentState

HITL_DISCLAIMER = "Informational AI draft — requires human clinical review before export"
HITL_REJECTED_MESSAGE = (
    "Export blocked: proposed clinical summary was rejected during human-in-the-loop review."
)


class HumanReviewAgent:
    """Pauses LangGraph execution via interrupt() for clinician approval/rejection."""

    def __call__(self, state: MedicalAgentState) -> Dict[str, Any]:
        t0 = time.perf_counter()
        require_review = bool(state.get("require_human_review", False))
        trace = list(state.get("agent_trace", []))
        steps = int(state.get("steps_executed", 4)) + 1
        proposed_summary = (state.get("final_answer") or "").strip()

        if not require_review:
            latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            trace.append({
                "step": steps,
                "agent_name": "Human Review Agent",
                "node": "human_review",
                "status": "not_required",
                "latency_ms": latency_ms,
                "llm_calls": 0,
                "tokens_used": 0,
                "input_summary": "require_human_review=False",
                "output_summary": "HITL bypassed.",
            })
            return {
                "approval_status": "not_required",
                "reviewed_summary": proposed_summary,
                "agent_trace": trace,
                "steps_executed": steps,
            }

        docs = state.get("retrieved_documents") or []
        citations: List[Dict[str, Any]] = [
            {
                "document_id": d.get("document_id"),
                "section": d.get("section"),
                "chunk_id": d.get("chunk_id"),
            }
            for d in docs[:6]
        ]

        pending_payload = {
            "type": "clinical_hitl_review",
            "thread_id": state.get("thread_id", "default"),
            "patient_id": state.get("patient_id") or ", ".join(state.get("patient_ids", [])) or "corpus",
            "proposed_summary": proposed_summary,
            "citations": citations,
            "evidence_sufficient": bool(state.get("evidence_sufficient", False)),
            "conflicts_detected": list(state.get("conflicts_detected") or []),
            "coordination_status": state.get("coordination_status", "complete"),
            "approval_status": "pending",
            "disclaimer": HITL_DISCLAIMER,
        }

        # Graph pauses cleanly here and yields checkpoint state until Command(resume=...) is called
        resume_val = interrupt(pending_payload)

        if isinstance(resume_val, dict):
            decision = str(resume_val.get("decision", "rejected")).strip().lower()
            reviewer = str(resume_val.get("reviewer", "Clinician")).strip() or "Clinician"
            notes = str(resume_val.get("notes", "")).strip()
        else:
            decision = str(resume_val or "rejected").strip().lower()
            reviewer = "Clinician"
            notes = ""

        if decision in ("approve", "approved", "accept", "accepted"):
            approval_status = "approved"
            reviewed_summary = proposed_summary
            final_answer = proposed_summary
            status_label = "approved"
        else:
            approval_status = "rejected"
            reviewed_summary = ""
            final_answer = HITL_REJECTED_MESSAGE
            status_label = "rejected"

        review_meta = {
            "decision": approval_status,
            "reviewer": reviewer,
            "notes": notes,
            "reviewed_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        }
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        trace.append({
            "step": steps,
            "agent_name": "Human Review Agent",
            "node": "human_review",
            "status": status_label,
            "latency_ms": latency_ms,
            "llm_calls": 0,
            "tokens_used": 0,
            "input_summary": f"reviewer={reviewer}",
            "output_summary": f"approval_status={approval_status} | export_unlocked={bool(reviewed_summary)}",
        })

        rev_env, rev_viols = build_envelope(
            agent_name="HumanReviewAgent",
            task_id="hitl_review",
            status="ok" if approval_status == "approved" else "abstained",
            result={
                "approval_status": approval_status,
                "reviewer": reviewer,
                "export_unlocked": bool(reviewed_summary),
            },
            evidence=docs,
            errors=[],
            confidence=1.0 if approval_status == "approved" else 0.0,
            correlation_id=state.get("correlation_id"),
            authorized_patient_ids=list(state.get("authorized_patient_ids") or []),
        )

        return {
            "approval_status": approval_status,
            "reviewed_summary": reviewed_summary,
            "final_answer": final_answer,
            "review_metadata": review_meta,
            "agent_messages": [rev_env] if rev_env else [],
            "contract_violations": rev_viols,
            "agent_trace": trace,
            "steps_executed": steps,
        }
