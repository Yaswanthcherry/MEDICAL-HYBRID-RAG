"""
Shared LangGraph Multi-Agent State for Day 11–14 Clinical Orchestration.

Supports thread-scoped message history (`add_messages`), HITL checkpoints,
parallel fan-in branch accumulation, structured `AgentMessageEnvelope` passing,
conflict detection, partial-failure coordination status, and contract validation.
"""
from __future__ import annotations

import uuid
from typing import Annotated, Any, Dict, List, Optional, TypedDict

from langchain_core.messages import AnyMessage, HumanMessage
from langgraph.graph.message import add_messages


def _append_or_reset_branches(
    existing: Optional[List[Dict[str, Any]]],
    incoming: Optional[List[Dict[str, Any]]],
) -> List[Dict[str, Any]]:
    """Reducer allowing within-turn fan-in accumulation while resetting cleanly per turn."""
    if not incoming:
        return list(existing or [])
    if any(isinstance(item, dict) and item.get("__reset__") for item in incoming):
        return [item for item in incoming if not (isinstance(item, dict) and item.get("__reset__"))]
    return list(existing or []) + list(incoming)


class MedicalAgentState(TypedDict, total=False):
    """Typed shared state passed across Supervisor, Subgraphs, Analysis, Response & HITL."""

    messages: Annotated[List[AnyMessage], add_messages]
    question: str
    raw_question: str
    thread_id: str
    patient_id: str
    patient_ids: List[str]
    authorized_patient_ids: List[str]
    task_type: str
    execution_mode: str  # "parallel" | "sequential"
    route_branch: str  # "general_direct" | "parallel_clinical" | "abstain_fast"
    parallel_branch_results: Annotated[List[Dict[str, Any]], _append_or_reset_branches]
    branch_latencies_ms: Dict[str, float]
    parallel_wall_ms: float
    retrieved_documents: List[Dict[str, Any]]
    validation_report: Dict[str, Any]
    analysis: str
    final_answer: str
    structured_output: Optional[Dict[str, Any]]
    output_validation_errors: List[Dict[str, Any]]
    evidence_sufficient: bool
    require_human_review: bool
    approval_status: str  # "not_required" | "pending" | "approved" | "rejected"
    reviewed_summary: str
    review_metadata: Dict[str, Any]
    access_denied: bool
    agent_trace: List[Dict[str, Any]]
    agent_messages: Annotated[List[Dict[str, Any]], _append_or_reset_branches]
    conflicts_detected: List[Dict[str, Any]]
    coordination_status: str  # "complete" | "degraded_partial" | "conflict_flagged" | "abstained"
    contract_violations: Annotated[List[Dict[str, Any]], _append_or_reset_branches]
    correlation_id: str
    errors: List[str]
    node_errors: List[Dict[str, Any]]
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
    execution_mode: str = "parallel",
    route_branch: str = "parallel_clinical",
    require_human_review: bool = False,
    access_denied: bool = False,
    max_steps: int = 6,
    correlation_id: Optional[str] = None,
) -> MedicalAgentState:
    """Create a strictly bounded initial MedicalAgentState for sequential or parallel graphs."""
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
        execution_mode=execution_mode if execution_mode in ("parallel", "sequential") else "parallel",
        route_branch=route_branch,
        parallel_branch_results=[{"__reset__": True}],
        branch_latencies_ms={},
        parallel_wall_ms=0.0,
        retrieved_documents=[],
        validation_report={},
        analysis="",
        final_answer="",
        structured_output=None,
        output_validation_errors=[],
        evidence_sufficient=False,
        require_human_review=bool(require_human_review),
        approval_status="pending" if require_human_review else "not_required",
        reviewed_summary="",
        review_metadata={},
        access_denied=bool(access_denied),
        agent_trace=[],
        agent_messages=[{"__reset__": True}],
        conflicts_detected=[],
        coordination_status="complete",
        contract_violations=[{"__reset__": True}],
        correlation_id=correlation_id or uuid.uuid4().hex[:12],
        errors=[],
        node_errors=[],
        steps_executed=0,
        max_steps=min(6, max(1, int(max_steps))),
    )
