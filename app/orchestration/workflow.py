"""
Compiled LangGraph Multi-Agent Workflow with Checkpointing & HITL Review (Day 11 & Day 12).

Connects:
  START -> "retrieve" (RetrievalAgent)
        -> "analyze" (AnalysisAgent)
        -> "respond" (ResponseAgent)
        -> conditional HITL -> "human_review" (HumanReviewAgent via interrupt()) -> END
Persisted per `thread_id` via LangGraph `MemorySaver`.
"""
from __future__ import annotations

import time
from typing import Any, Dict, List, Optional

from langgraph.graph import END, START, StateGraph
from langgraph.types import Command

from agents.analysis_agent import AnalysisAgent
from agents.response_agent import ResponseAgent
from agents.retrieval_agent import RetrievalAgent
from agents.review_agent import HITL_DISCLAIMER, HumanReviewAgent
from agents.supervisor_agent import SupervisorAgent
from memory.conversation_memory import ThreadConversationMemory

from .checkpointing import (
    CHECKPOINT_NAMESPACE,
    build_thread_config,
    compile_with_memory,
    create_memory_checkpointer,
    inspect_thread_checkpoint,
)
from .state import MedicalAgentState


def build_medical_workflow(
    pipeline,
    supervisor: Optional[SupervisorAgent] = None,
    checkpointer=None,
):
    """Build and compile the checkpointed LangGraph StateGraph(MedicalAgentState)."""
    sup = supervisor or SupervisorAgent(max_steps=5)
    retrieval_node = RetrievalAgent(pipeline=pipeline)
    analysis_node = AnalysisAgent(pipeline=pipeline)
    response_node = ResponseAgent()
    review_node = HumanReviewAgent()

    graph = StateGraph(MedicalAgentState)
    graph.add_node("retrieve", retrieval_node)
    graph.add_node("analyze", analysis_node)
    graph.add_node("respond", response_node)
    graph.add_node("human_review", review_node)

    graph.add_edge(START, "retrieve")
    graph.add_conditional_edges(
        "retrieve",
        sup.next_after_retrieve,
        {
            "analyze": "analyze",
            "respond": "respond",
            "__end__": END,
        },
    )
    graph.add_conditional_edges(
        "analyze",
        sup.next_after_analyze,
        {
            "respond": "respond",
            "__end__": END,
        },
    )
    graph.add_conditional_edges(
        "respond",
        sup.next_after_respond,
        {
            "human_review": "human_review",
            "__end__": END,
        },
    )
    graph.add_edge("human_review", END)

    compiled, saver = compile_with_memory(graph, checkpointer=checkpointer or create_memory_checkpointer())
    return compiled, sup, saver


class MultiAgentMedicalRAG:
    """High-level controller executing checkpointed LangGraph workflows + HITL review."""

    def __init__(
        self,
        pipeline,
        max_steps: int = 5,
        memory: Optional[ThreadConversationMemory] = None,
        checkpointer=None,
    ):
        self.pipeline = pipeline
        self.supervisor = SupervisorAgent(max_steps=max_steps)
        self.memory = memory or getattr(pipeline, "memory", None) or ThreadConversationMemory()
        self.app, self.supervisor, self.checkpointer = build_medical_workflow(
            pipeline=pipeline,
            supervisor=self.supervisor,
            checkpointer=checkpointer,
        )

    def _package_result(
        self,
        raw_result: Dict[str, Any],
        thread_id: str,
        raw_question: str,
        resolved_question: str,
        coref_info: Dict[str, Any],
        total_ms: float,
    ) -> Dict[str, Any]:
        ckpt = inspect_thread_checkpoint(self.app, thread_id)
        interrupts = raw_result.get("__interrupt__") or ckpt.get("interrupts") or []
        interrupt_pending = bool(interrupts) or ckpt.get("interrupt_pending", False)

        # Retrieve full persisted state when interrupted so callers see proposed draft + trace
        values = dict(raw_result)
        if interrupt_pending:
            snap = self.app.get_state(build_thread_config(thread_id))
            values = dict(getattr(snap, "values", None) or values)

        agent_trace = list(values.get("agent_trace", []))
        docs = list(values.get("retrieved_documents", []))
        evidence_sufficient = bool(values.get("evidence_sufficient", False))
        access_denied = bool(values.get("access_denied", False))

        total_llm_calls = sum(int(t.get("llm_calls", 0)) for t in agent_trace)
        total_tokens = sum(int(t.get("tokens_used", 0)) for t in agent_trace)
        retrieval_ms = sum(float(t.get("latency_ms", 0.0)) for t in agent_trace if t.get("node") == "retrieve")
        analysis_ms = sum(float(t.get("latency_ms", 0.0)) for t in agent_trace if t.get("node") == "analyze")
        supervisor_ms = sum(float(t.get("latency_ms", 0.0)) for t in agent_trace if t.get("node") == "supervisor")
        response_ms = sum(float(t.get("latency_ms", 0.0)) for t in agent_trace if t.get("node") == "respond")

        if interrupt_pending:
            approval_status = "pending"
            reviewed_summary = ""
            intr_payload = getattr(interrupts[0], "value", interrupts[0]) if interrupts else {}
            proposed = values.get("final_answer", "")
            answer = f"{proposed}\n\n*[{HITL_DISCLAIMER}]*" if proposed else HITL_DISCLAIMER
        else:
            approval_status = values.get("approval_status", "not_required")
            reviewed_summary = values.get("reviewed_summary", "")
            intr_payload = None
            answer = values.get("final_answer", "")

        trace = {
            "multi_agent_rag": True,
            "checkpointed": True,
            "thread_id": thread_id,
            "original_query": raw_question,
            "resolved_query": resolved_question,
            "coreference_applied": bool(coref_info.get("coreference_applied", False)),
            "coreference_reason": coref_info.get("reason", ""),
            "task_type": values.get("task_type", ""),
            "patient_id": values.get("patient_id", ""),
            "patient_ids": list(values.get("patient_ids", [])),
            "authorized_patient_ids": list(values.get("authorized_patient_ids", [])),
            "access_denied": access_denied,
            "evidence_sufficient": evidence_sufficient,
            "should_abstain": (not evidence_sufficient) or access_denied,
            "abstained_no_context": (not evidence_sufficient) or access_denied,
            "require_human_review": bool(values.get("require_human_review", False)),
            "approval_status": approval_status,
            "pending_review": interrupt_pending,
            "reviewed_summary": reviewed_summary,
            "review_metadata": values.get("review_metadata", {}),
            "checkpoint_message_count": ckpt.get("message_count", 0),
            "checkpoint_next_nodes": ckpt.get("next_nodes", []),
            "steps_executed": int(values.get("steps_executed", len(agent_trace))),
            "max_steps": int(values.get("max_steps", 5)),
            "agent_trace": agent_trace,
            "errors": list(values.get("errors", [])),
            "llm_calls": total_llm_calls,
            "tokens_used": total_tokens,
            "supervisor_ms": round(supervisor_ms, 2),
            "retrieval_ms": round(retrieval_ms, 2),
            "analysis_ms": round(analysis_ms, 2),
            "response_ms": round(response_ms, 2),
            "rerank_ms": 0.0,
            "llm_ms": round(analysis_ms, 2) if total_llm_calls > 0 else 0.0,
            "total_ms": total_ms,
            "mode": f"langgraph::{values.get('task_type', 'multi_agent')}",
            "num_chunks": len(docs),
        }
        self.pipeline.last_trace = trace

        return {
            "answer": answer,
            "proposed_summary": values.get("final_answer", ""),
            "sources": docs if evidence_sufficient else [],
            "state": values,
            "trace": trace,
            "agent_trace": agent_trace,
            "evidence_sufficient": evidence_sufficient,
            "access_denied": access_denied,
            "thread_id": thread_id,
            "task_type": values.get("task_type", ""),
            "patient_ids": list(values.get("patient_ids", [])),
            "approval_status": approval_status,
            "pending_review": interrupt_pending,
            "reviewed_summary": reviewed_summary,
            "interrupt_payload": intr_payload,
            "llm_calls": total_llm_calls,
            "tokens_used": total_tokens,
            "errors": list(values.get("errors", [])),
        }

    def run(
        self,
        question: str,
        patient_id: Optional[str] = None,
        thread_id: str = "default",
        authorized_patient_ids: Optional[List[str]] = None,
        require_human_review: bool = False,
    ) -> Dict[str, Any]:
        """Run Supervisor + Checkpointed LangGraph workflow for *thread_id*."""
        t0 = time.perf_counter()
        if hasattr(self.pipeline, "_sync_llm"):
            self.pipeline._sync_llm()

        tid = (thread_id or "default").strip() or "default"
        coref = self.memory.resolve_followup(
            thread_id=tid,
            query=question,
            authorized_patient_ids=authorized_patient_ids,
        )
        resolved_q = coref["resolved_query"]

        initial_state = self.supervisor.plan_initial_state(
            question=resolved_q,
            raw_question=question,
            thread_id=tid,
            explicit_patient_id=patient_id,
            inherited_patient_ids=coref.get("resolved_patient_ids", []),
            authorized_patient_ids=authorized_patient_ids,
            require_human_review=require_human_review,
            access_denied=coref.get("access_denied", False),
            access_denied_reason=coref.get("reason", ""),
        )

        config = build_thread_config(tid, checkpoint_ns=CHECKPOINT_NAMESPACE)
        raw_out = self.app.invoke(initial_state, config=config)
        total_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        packaged = self._package_result(
            raw_result=raw_out,
            thread_id=tid,
            raw_question=question,
            resolved_question=resolved_q,
            coref_info=coref,
            total_ms=total_ms,
        )

        # Store valid turns in thread-scoped conversation memory (never store access-denied turns)
        if not packaged["access_denied"]:
            self.memory.add_user_message(tid, question, patient_ids=packaged["patient_ids"])
            if not packaged["pending_review"] and packaged["evidence_sufficient"]:
                self.memory.add_assistant_message(
                    tid,
                    packaged["answer"],
                    patient_ids=packaged["patient_ids"],
                    topics=coref.get("resolved_topics"),
                )

        return packaged

    def resume_review(
        self,
        thread_id: str,
        decision: str,
        reviewer: str = "Clinician",
        notes: str = "",
    ) -> Dict[str, Any]:
        """Resume a paused HITL checkpoint via LangGraph Command(resume=...)."""
        t0 = time.perf_counter()
        tid = (thread_id or "default").strip() or "default"
        config = build_thread_config(tid, checkpoint_ns=CHECKPOINT_NAMESPACE)
        cmd = Command(
            resume={
                "decision": decision,
                "reviewer": reviewer,
                "notes": notes,
            }
        )
        resumed = self.app.invoke(cmd, config=config)
        total_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        ckpt = inspect_thread_checkpoint(self.app, tid)
        approval_status = resumed.get("approval_status", ckpt.get("approval_status", "rejected"))
        reviewed_summary = resumed.get("reviewed_summary", "")
        final_answer = resumed.get("final_answer", "")
        patient_ids = list(resumed.get("patient_ids", []))

        if approval_status == "approved" and reviewed_summary:
            self.memory.add_assistant_message(tid, reviewed_summary, patient_ids=patient_ids)

        return {
            "thread_id": tid,
            "approval_status": approval_status,
            "reviewed_summary": reviewed_summary,
            "final_answer": final_answer,
            "review_metadata": resumed.get("review_metadata", {}),
            "checkpoint": ckpt,
            "agent_trace": list(resumed.get("agent_trace", [])),
            "resume_ms": total_ms,
        }

    def get_checkpoint_state(self, thread_id: str) -> Dict[str, Any]:
        return inspect_thread_checkpoint(self.app, thread_id)
