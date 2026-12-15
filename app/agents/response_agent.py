"""
Response Agent for Day 11 & Day 12 Multi-Agent LangGraph Orchestration.

Validates final evidence sufficiency and grounded analysis before returning `final_answer`,
handles access-control denials, and appends assistant response messages cleanly to state.
"""
from __future__ import annotations

import time
from typing import Any, Dict

from langchain_core.messages import AIMessage

from orchestration.state import MedicalAgentState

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

        if access_denied:
            final_answer = ACCESS_DENIED_MESSAGE
            status = "access_denied"
            updated_sufficient = False
        elif not evidence_sufficient or not analysis:
            final_answer = ABSTENTION_MESSAGE
            status = "abstained"
            updated_sufficient = False
        else:
            final_answer = analysis
            status = "answered"
            updated_sufficient = True

        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        trace.append({
            "step": steps,
            "agent_name": "Response Agent",
            "node": "respond",
            "status": status,
            "latency_ms": latency_ms,
            "llm_calls": 0,
            "tokens_used": 0,
            "input_summary": f"evidence_sufficient={evidence_sufficient}, analysis_chars={len(analysis)}",
            "output_summary": final_answer.replace("\n", " ")[:140],
        })

        return {
            "messages": [AIMessage(content=final_answer)],
            "final_answer": final_answer,
            "evidence_sufficient": updated_sufficient,
            "agent_trace": trace,
            "steps_executed": steps,
        }
