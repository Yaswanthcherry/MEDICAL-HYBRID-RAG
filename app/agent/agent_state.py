"""
Agent State Definition for Day 10 Agentic RAG.
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional, TypedDict


class AgentState(TypedDict, total=False):
    """Structured state tracked across the agent's bounded decide-execute-verify loop."""

    question: str
    patient_id: Optional[str]
    selected_tool: str
    tool_arguments: Dict[str, Any]
    decision_source: str
    decision_reason: str
    fallback_triggered: bool
    tool_calls_made: List[Dict[str, Any]]
    retrieved_documents: List[Dict[str, Any]]
    evidence: Dict[str, Any]
    answer: str
    retry_count: int
    max_retries: int
    max_tool_calls: int
    abstained: bool
    retrieval_skipped: bool
    status: str


def create_initial_state(
    question: str,
    patient_id: Optional[str] = None,
    max_retries: int = 1,
    max_tool_calls: int = 2,
) -> AgentState:
    """Build a bounded initial AgentState (caps enforced: max_retries<=1, max_tool_calls<=2)."""
    return AgentState(
        question=(question or "").strip(),
        patient_id=patient_id.strip().upper() if isinstance(patient_id, str) and patient_id.strip() else None,
        selected_tool="",
        tool_arguments={},
        decision_source="",
        decision_reason="",
        fallback_triggered=False,
        tool_calls_made=[],
        retrieved_documents=[],
        evidence={},
        answer="",
        retry_count=0,
        max_retries=min(1, max(0, int(max_retries))),
        max_tool_calls=min(2, max(1, int(max_tool_calls))),
        abstained=False,
        retrieval_skipped=False,
        status="initialized",
    )
