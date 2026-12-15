"""
Shared LangGraph Multi-Agent State for Day 11 & Day 12 Clinical Orchestration.
"""
from __future__ import annotations

from typing import Annotated, Any, Dict, List, Optional, TypedDict

from langchain_core.messages import AnyMessage, HumanMessage
from langgraph.graph.message import add_messages


class MedicalAgentState(TypedDict, total=False):
    """Typed shared state passed across Supervisor -> Retrieve -> Analyze -> Respond -> Human Review."""

    messages: Annotated[List[AnyMessage], add_messages]
    question: str
    raw_question: str
    thread_id: str
    patient_id: str
    patient_ids: List[str]
    authorized_patient_ids: List[str]
    task_type: str
    retrieved_documents: List[Dict[str, Any]]
    analysis: str
    final_answer: str
    evidence_sufficient: bool
    require_human_review: bool
    approval_status: str  # "not_required" | "pending" | "approved" | "rejected"
    reviewed_summary: str
    review_metadata: Dict[str, Any]
    access_denied: bool
    agent_trace: List[Dict[str, Any]]
    errors: List[str]
    steps_executed: int
    max_steps: int


def create_initial_medical_state(
    question: str,
    raw_question: Optional[str] = None,
    thread_id: str = "default",
    patient_id: str = "",
    patient_ids: List[str] | None = None,
    authorized_patient_ids: List[str] | None = None,
    task_type: str = "single_patient_lookup",
    require_human_review: bool = False,
    access_denied: bool = False,
    max_steps: int = 5,
) -> MedicalAgentState:
    """Create a strictly bounded initial MedicalAgentState with checkpoint/HITL metadata."""
    valid_ids = [pid.strip().upper() for pid in (patient_ids or []) if pid and pid.strip()]
    auth_ids = (
        [pid.strip().upper() for pid in authorized_patient_ids if pid and pid.strip()]
        if authorized_patient_ids is not None
        else list(valid_ids)
    )
    single_pid = (
        patient_id.strip().upper()
        if patient_id and patient_id.strip()
        else (valid_ids[0] if len(valid_ids) == 1 else "")
    )
    raw_q = (raw_question or question or "").strip()

    return MedicalAgentState(
        messages=[HumanMessage(content=raw_q)] if raw_q else [],
        question=(question or "").strip(),
        raw_question=raw_q,
        thread_id=(thread_id or "default").strip() or "default",
        patient_id=single_pid,
        patient_ids=valid_ids,
        authorized_patient_ids=auth_ids,
        task_type=task_type,
        retrieved_documents=[],
        analysis="",
        final_answer="",
        evidence_sufficient=False,
        require_human_review=bool(require_human_review),
        approval_status="pending" if require_human_review else "not_required",
        reviewed_summary="",
        review_metadata={},
        access_denied=bool(access_denied),
        agent_trace=[],
        errors=[],
        steps_executed=0,
        max_steps=min(5, max(1, int(max_steps))),
    )
