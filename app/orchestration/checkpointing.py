"""
LangGraph Memory Checkpointing & State Inspection Utilities (Day 12).
"""
from __future__ import annotations

from typing import Any, Dict, Optional

from langgraph.checkpoint.memory import MemorySaver

CHECKPOINT_NAMESPACE = "medical_hybrid_rag_v1"


def create_memory_checkpointer() -> MemorySaver:
    """Instantiate a LangGraph in-memory checkpoint saver for thread persistence."""
    return MemorySaver()


def compile_with_memory(
    graph,
    checkpointer: Optional[MemorySaver] = None,
):
    """Compile *graph* (`StateGraph`) attached to a LangGraph `MemorySaver` checkpointer."""
    saver = checkpointer or create_memory_checkpointer()
    return graph.compile(checkpointer=saver), saver


def build_thread_config(
    thread_id: str,
    checkpoint_ns: str = CHECKPOINT_NAMESPACE,
) -> Dict[str, Any]:
    """Return LangGraph runnable config scoped strictly to *thread_id*."""
    tid = (thread_id or "default").strip() or "default"
    # Note: Do not override LangGraph's internal `checkpoint_ns` (which is reserved
    # for subgraph paths); namespace isolation is carried via metadata + thread_id.
    return {
        "configurable": {
            "thread_id": tid,
        },
        "metadata": {
            "checkpoint_namespace": checkpoint_ns,
        },
    }


def inspect_thread_checkpoint(
    compiled_graph,
    thread_id: str,
    checkpoint_ns: str = CHECKPOINT_NAMESPACE,
) -> Dict[str, Any]:
    """Safely inspect persisted checkpoint snapshot & pending interrupts for *thread_id*."""
    cfg = build_thread_config(thread_id, checkpoint_ns=checkpoint_ns)
    try:
        snapshot = compiled_graph.get_state(cfg)
    except Exception as exc:
        return {
            "thread_id": thread_id,
            "has_checkpoint": False,
            "next_nodes": [],
            "interrupt_pending": False,
            "approval_status": "unknown",
            "message_count": 0,
            "error": str(exc),
        }

    values = dict(getattr(snapshot, "values", None) or {})
    next_nodes = list(getattr(snapshot, "next", ()) or ())
    tasks = list(getattr(snapshot, "tasks", ()) or ())
    interrupts = []
    for t in tasks:
        t_ints = getattr(t, "interrupts", None) or ()
        for intr in t_ints:
            interrupts.append(getattr(intr, "value", intr))

    return {
        "thread_id": cfg["configurable"]["thread_id"],
        "has_checkpoint": bool(values),
        "next_nodes": next_nodes,
        "interrupt_pending": bool(interrupts) or ("human_review" in next_nodes),
        "interrupts": interrupts,
        "approval_status": values.get("approval_status", "not_required"),
        "patient_id": values.get("patient_id", ""),
        "patient_ids": list(values.get("patient_ids", [])),
        "message_count": len(values.get("messages", [])),
        "reviewed_summary": values.get("reviewed_summary", ""),
        "steps_executed": values.get("steps_executed", 0),
    }
