"""
Compiled LangGraph Multi-Agent Workflow with Parallel Fan-Out Subgraphs,
Conditional Routing, Node-Level Retries, Checkpointing & HITL Review (Days 11–13).

Supports both Day 13 `"parallel"` execution mode:
  START -> entry_branch:
    - "general_direct" -> GeneralDirectAgent -> optional human_review -> END
    - "parallel_retrieve" -> ParallelRetrievalSubgraph + EvidenceValidationSubgraph:
        -> evidence_sufficient=True  -> "analyze" -> "respond" -> optional human_review -> END
        -> evidence_sufficient=False -> "abstain_fast" -> END
    - "retrieve" (sequential mode) -> "analyze" -> "respond" -> optional human_review -> END
"""
from __future__ import annotations

import os
import time
from typing import Any, Callable, Dict, List, Optional

from langchain_core.messages import AIMessage
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command

from agents.analysis_agent import AnalysisAgent
from agents.response_agent import ABSTENTION_MESSAGE, ACCESS_DENIED_MESSAGE, ResponseAgent
from agents.retrieval_agent import RetrievalAgent
from agents.review_agent import HITL_DISCLAIMER, HumanReviewAgent
from agents.supervisor_agent import SupervisorAgent
from memory.conversation_memory import ThreadConversationMemory

from .checkpointing import (
    CHECKPOINT_NAMESPACE,
    build_thread_config,
    compile_with_memory,
    create_memory_checkpointer,
    create_persistent_checkpointer,
    inspect_thread_checkpoint,
)
from .contracts import CoordinationLedger, build_envelope
from .state import MedicalAgentState
from .structured_output import build_abstention_structured_output
from schemas.clinical_output import DEFAULT_CLINICAL_DISCLAIMER, StructuredMedicalResponse
from services.reliability import RAGValidationError
from .subgraphs.evidence_subgraph import EvidenceValidationSubgraph
from .subgraphs.parallel_retrieval_subgraph import ParallelRetrievalSubgraph


class NonRetryableAgentError(PermissionError):
    """Raised when ACL/authorization or input validation fails (never retried)."""

GENERAL_KNOWLEDGE_PROMPT = """You are a concise, helpful medical AI assistant.
Answer the following general educational or conceptual question accurately and clearly in 2-4 sentences.
Do not claim patient-specific medical records were retrieved, because none are needed for this conceptual question.

Question: {question}
Answer:"""


def _is_non_retryable_error(exc: Exception) -> bool:
    """Authorization, permission, and validation errors must fail fast without retrying."""
    if isinstance(exc, (NonRetryableAgentError, PermissionError, RAGValidationError)):
        return True
    msg = str(exc).lower()
    return any(tok in msg for tok in ("access denied", "unauthorized", "permission", "acl"))


def _with_node_retry(
    node_name: str,
    fn: Callable[[MedicalAgentState], Dict[str, Any]],
    max_retries: int = 1,
) -> Callable[[MedicalAgentState], Dict[str, Any]]:
    """Wrap a LangGraph node with bounded retries, excluding auth/validation errors."""

    def wrapped(state: MedicalAgentState) -> Dict[str, Any]:
        node_errors = list(state.get("node_errors", []))
        errors = list(state.get("errors", []))
        attempts = 0
        last_exc: Optional[Exception] = None
        non_retryable = False
        while attempts <= max(0, int(max_retries)):
            attempts += 1
            try:
                out = fn(state)
                if node_errors and "node_errors" not in out:
                    out["node_errors"] = node_errors
                elif node_errors and "node_errors" in out:
                    out["node_errors"] = node_errors + list(out["node_errors"])
                return out
            except Exception as exc:
                last_exc = exc
                non_retryable = _is_non_retryable_error(exc)
                node_errors.append({
                    "node": node_name,
                    "attempt": attempts,
                    "retryable": not non_retryable,
                    "error_type": type(exc).__name__,
                    "message": str(exc),
                })
                if non_retryable:
                    break

        msg = f"Node `{node_name}` failed after {attempts} attempt(s): {type(last_exc).__name__}: {last_exc}"
        errors.append(msg)
        trace = list(state.get("agent_trace", []))
        steps = int(state.get("steps_executed", 1)) + 1
        trace.append({
            "step": steps,
            "agent_name": f"{node_name} (Error Guard)",
            "node": node_name,
            "status": "node_failed_recovered",
            "latency_ms": 0.0,
            "llm_calls": 0,
            "tokens_used": 0,
            "output_summary": msg[:160],
        })
        fail_env, fail_viols = build_envelope(
            agent_name=node_name,
            task_id=f"node_{node_name}",
            status="failed",
            result={"recovered": True, "attempts": attempts},
            evidence=[],
            errors=[{"node": node_name, "error_type": type(last_exc).__name__, "message": str(last_exc)}],
            confidence=0.0,
            correlation_id=state.get("correlation_id"),
            authorized_patient_ids=list(state.get("authorized_patient_ids") or []),
        )
        return {
            "evidence_sufficient": False,
            "coordination_status": "degraded_partial",
            "agent_messages": [fail_env] if fail_env else [],
            "contract_violations": fail_viols,
            "node_errors": node_errors,
            "errors": errors,
            "agent_trace": trace,
            "steps_executed": steps,
        }

    return wrapped


class GeneralDirectAgent:
    """Direct conceptual/general-knowledge answer node bypassing clinical retrieval."""

    def __init__(self, pipeline):
        self.pipeline = pipeline

    def __call__(self, state: MedicalAgentState) -> Dict[str, Any]:
        t0 = time.perf_counter()
        question = state.get("question", "")
        trace = list(state.get("agent_trace", []))
        errors = list(state.get("errors", []))
        steps = int(state.get("steps_executed", 1)) + 1
        llm_calls = 0
        tokens_used = 0

        try:
            prompt = GENERAL_KNOWLEDGE_PROMPT.format(question=question)
            llm_calls = 1
            ans = (self.pipeline.llm.generate(prompt, temperature=0.2) or "").strip()
            tokens_used = max(1, (len(prompt) + len(ans)) // 4)
            status = "answered_general_direct"
        except Exception as exc:
            ans = (
                "Retrieval-Augmented Generation (RAG) combines information retrieval "
                "from external documents with a language model to produce grounded answers."
            )
            errors.append(f"GeneralDirect fallback: {type(exc).__name__}: {exc}")
            status = "fallback_general_direct"

        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        trace.append({
            "step": steps,
            "agent_name": "General Direct Agent",
            "node": "general_direct",
            "status": status,
            "latency_ms": latency_ms,
            "llm_generation_ms": latency_ms if llm_calls > 0 else 0.0,
            "output_validation_ms": 0.0,
            "llm_calls": llm_calls,
            "prompt_tokens": (len(question) + 120) // 4 if llm_calls > 0 else 0,
            "completion_tokens": len(ans) // 4 if llm_calls > 0 else 0,
            "tokens_used": tokens_used,
            "tools_used": [],
            "input_summary": f"route_branch=general_direct, retrieval_skipped=True",
            "output_summary": ans.replace("\n", " ")[:140],
        })
        is_fallback = status == "fallback_general_direct"
        gd_struct = StructuredMedicalResponse(
            status="ok",
            patient_ids=[],
            summary=ans,
            findings=[],
            citations=[],
            missing_evidence=[],
            conflicts=[],
            confidence=0.75 if is_fallback else 0.95,
            requires_human_review=bool(state.get("require_human_review", False)),
            disclaimer=DEFAULT_CLINICAL_DISCLAIMER,
            parse_mode="deterministic_fallback" if is_fallback else "llm_structured",
            repair_attempts=0,
        ).model_dump()
        gd_env, gd_viols = build_envelope(
            agent_name="GeneralDirectAgent",
            task_id="general_direct",
            status="partial" if is_fallback else "ok",
            result={"retrieval_skipped": True, "llm_calls": llm_calls, "answer_chars": len(ans)},
            evidence=[],
            errors=[{"message": e} for e in errors] if is_fallback else [],
            confidence=0.75 if is_fallback else 0.95,
            correlation_id=state.get("correlation_id"),
            authorized_patient_ids=list(state.get("authorized_patient_ids") or []),
        )
        return {
            "retrieved_documents": [],
            "evidence_sufficient": True,
            "coordination_status": "degraded_partial" if is_fallback else "complete",
            "agent_messages": [gd_env] if gd_env else [],
            "contract_violations": gd_viols,
            "analysis": ans,
            "final_answer": ans,
            "structured_output": gd_struct,
            "output_validation_errors": [],
            "messages": [AIMessage(content=ans)],
            "agent_trace": trace,
            "errors": errors,
            "steps_executed": steps,
        }


class ParallelRetrieveNode:
    """Fan-out Parallel Retrieval Subgraph + Evidence Validation Subgraph node."""

    def __init__(
        self,
        pipeline,
        parallel_subgraph: Optional[ParallelRetrievalSubgraph] = None,
        evidence_subgraph: Optional[EvidenceValidationSubgraph] = None,
    ):
        self.pipeline = pipeline
        self.parallel_subgraph = parallel_subgraph or ParallelRetrievalSubgraph(pipeline=pipeline)
        self.evidence_subgraph = evidence_subgraph or EvidenceValidationSubgraph()

    def __call__(self, state: MedicalAgentState) -> Dict[str, Any]:
        t0 = time.perf_counter()
        question = state.get("question", "")
        single_pid = (state.get("patient_id") or "").strip().upper()
        authorized_pids = [p.strip().upper() for p in (state.get("patient_ids") or []) if p]
        task_type = state.get("task_type", "single_patient_lookup")
        trace = list(state.get("agent_trace", []))
        errors = list(state.get("errors", []))
        existing_node_errors = list(state.get("node_errors", []))
        steps = int(state.get("steps_executed", 1)) + 1

        if state.get("access_denied"):
            latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            trace.append({
                "step": steps,
                "agent_name": "Parallel Retrieval Subgraph",
                "node": "parallel_retrieve",
                "status": "blocked_unauthorized",
                "latency_ms": latency_ms,
                "llm_calls": 0,
                "tokens_used": 0,
                "tools_used": [],
                "input_summary": f"thread={state.get('thread_id')}",
                "output_summary": "Parallel retrieval blocked due to unauthorized patient ID.",
            })
            blk_env, blk_viols = build_envelope(
                agent_name="ParallelRetrieveNode",
                task_id="parallel_retrieve",
                status="abstained",
                result={"blocked_unauthorized": True},
                evidence=[],
                errors=[{"message": "Unauthorized patient access blocked"}],
                confidence=0.0,
                correlation_id=state.get("correlation_id"),
                authorized_patient_ids=list(state.get("authorized_patient_ids") or []),
            )
            return {
                "retrieved_documents": [],
                "evidence_sufficient": False,
                "coordination_status": "abstained",
                "agent_messages": [blk_env] if blk_env else [],
                "contract_violations": blk_viols,
                "agent_trace": trace,
                "errors": errors,
                "steps_executed": steps,
            }

        corr_id = state.get("correlation_id") or None
        auth_scope = list(state.get("authorized_patient_ids") or [])
        p_out = self.parallel_subgraph.run(
            question=question,
            patient_id=single_pid,
            patient_ids=authorized_pids,
            authorized_patient_ids=auth_scope,
            task_type=task_type,
            top_k=5,
            correlation_id=corr_id,
        )
        raw_docs = p_out.get("retrieved_documents", [])
        branch_latencies = dict(p_out.get("branch_latencies_ms", {}))
        parallel_wall_ms = float(p_out.get("parallel_wall_ms", 0.0))
        sub_errors = list(p_out.get("node_errors", []))
        tools_used = list(p_out.get("tools_used", []))
        sub_envelopes = list(p_out.get("agent_messages") or [])
        sub_violations = list(p_out.get("contract_violations") or [])

        val_out = self.evidence_subgraph.run(
            question=question,
            retrieved_documents=raw_docs,
            patient_ids=authorized_pids,
            authorized_patient_ids=auth_scope,
            access_denied=bool(state.get("access_denied")),
            correlation_id=corr_id,
        )
        docs = val_out.get("filtered_documents", raw_docs)
        evidence_sufficient = bool(val_out.get("evidence_sufficient"))
        validation_report = val_out.get("validation_report", {})
        conflicts = list(val_out.get("conflicts_detected") or [])
        escalation_hitl = bool(state.get("require_human_review", False) or val_out.get("require_human_review_escalation", False))
        if val_out.get("agent_envelope") is not None:
            sub_envelopes.append(val_out["agent_envelope"])
        sub_violations.extend(val_out.get("contract_violations") or [])
        branch_latencies["evidence_validation"] = float(val_out.get("validation_ms", 0.0))

        all_node_errors = existing_node_errors + sub_errors
        ledger_sum = CoordinationLedger.summarize(
            envelopes=sub_envelopes,
            node_errors=all_node_errors,
            conflicts_detected=conflicts,
            contract_violations=sub_violations,
            evidence_sufficient=evidence_sufficient,
            access_denied=False,
        )

        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        status = "retrieved_sufficient" if evidence_sufficient else "retrieved_insufficient"
        trace.append({
            "step": steps,
            "agent_name": "Parallel Retrieval Subgraph",
            "node": "parallel_retrieve",
            "status": status,
            "latency_ms": latency_ms,
            "llm_calls": 0,
            "tokens_used": 0,
            "tools_used": tools_used,
            "branch_latencies_ms": branch_latencies,
            "parallel_wall_ms": parallel_wall_ms,
            "input_summary": f"task={task_type}, pids={authorized_pids or ['unscoped']}",
            "output_summary": (
                f"chunks={len(docs)}, wall_ms={parallel_wall_ms}, "
                f"status={validation_report.get('status')}, sufficient={evidence_sufficient}, "
                f"conflicts={len(conflicts)}, branch_errors={len(sub_errors)}"
            ),
        })
        return {
            "retrieved_documents": docs,
            "evidence_sufficient": evidence_sufficient,
            "validation_report": validation_report,
            "conflicts_detected": conflicts,
            "require_human_review": escalation_hitl,
            "coordination_status": ledger_sum["coordination_status"],
            "agent_messages": sub_envelopes,
            "contract_violations": sub_violations,
            "branch_latencies_ms": branch_latencies,
            "parallel_wall_ms": parallel_wall_ms,
            "node_errors": all_node_errors,
            "agent_trace": trace,
            "errors": errors,
            "steps_executed": steps,
        }


class AbstainFastNode:
    """Fast abstention / denial node skipping LLM analysis when evidence is insufficient."""

    def __call__(self, state: MedicalAgentState) -> Dict[str, Any]:
        t0 = time.perf_counter()
        access_denied = bool(state.get("access_denied", False))
        trace = list(state.get("agent_trace", []))
        steps = int(state.get("steps_executed", 2)) + 1

        if access_denied:
            final_answer = ACCESS_DENIED_MESSAGE
            status = "access_denied"
        else:
            final_answer = ABSTENTION_MESSAGE
            status = "abstained_fast"

        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        trace.append({
            "step": steps,
            "agent_name": "Fast Abstention Gate",
            "node": "abstain_fast",
            "status": status,
            "latency_ms": latency_ms,
            "llm_calls": 0,
            "tokens_used": 0,
            "input_summary": f"access_denied={access_denied}, evidence_sufficient=False",
            "output_summary": final_answer[:140],
        })
        abs_struct = build_abstention_structured_output(
            reason=str((state.get("validation_report") or {}).get("reason") or ("Unauthorized patient scope." if access_denied else "Undocumented or insufficient evidence.")),
            patient_ids=list(state.get("patient_ids") or []),
            retrieved_documents=list(state.get("retrieved_documents") or []),
            authorized_patient_ids=list(state.get("authorized_patient_ids") or []),
            access_denied=access_denied,
        )
        abs_env, abs_viols = build_envelope(
            agent_name="AbstainFastNode",
            task_id="fast_abstention",
            status="abstained",
            result={"access_denied": access_denied, "abstained": True, "parse_mode": "short_circuit_abstention"},
            evidence=[],
            errors=[],
            confidence=0.0,
            correlation_id=state.get("correlation_id"),
            authorized_patient_ids=list(state.get("authorized_patient_ids") or []),
        )
        return {
            "final_answer": final_answer,
            "structured_output": abs_struct,
            "output_validation_errors": [],
            "evidence_sufficient": False,
            "coordination_status": "abstained",
            "agent_messages": [abs_env] if abs_env else [],
            "contract_violations": abs_viols,
            "messages": [AIMessage(content=final_answer)],
            "agent_trace": trace,
            "steps_executed": steps,
        }


def build_medical_workflow(
    pipeline,
    supervisor: Optional[SupervisorAgent] = None,
    checkpointer=None,
    max_node_retries: int = 1,
):
    """Build and compile the Day 13 checkpointed StateGraph with subgraphs & conditional routing."""
    sup = supervisor or SupervisorAgent(max_steps=6)
    shared_evidence_subgraph = EvidenceValidationSubgraph()
    parallel_node = ParallelRetrieveNode(pipeline=pipeline, evidence_subgraph=shared_evidence_subgraph)
    retrieval_node = RetrievalAgent(pipeline=pipeline, evidence_subgraph=shared_evidence_subgraph)
    general_node = GeneralDirectAgent(pipeline=pipeline)
    analysis_node = AnalysisAgent(pipeline=pipeline)
    abstain_node = AbstainFastNode()
    response_node = ResponseAgent()
    review_node = HumanReviewAgent()

    graph = StateGraph(MedicalAgentState)
    graph.add_node("general_direct", _with_node_retry("general_direct", general_node, max_node_retries))
    graph.add_node("parallel_retrieve", _with_node_retry("parallel_retrieve", parallel_node, max_node_retries))
    graph.add_node("retrieve", _with_node_retry("retrieve", retrieval_node, max_node_retries))
    graph.add_node("analyze", _with_node_retry("analyze", analysis_node, max_node_retries))
    graph.add_node("abstain_fast", abstain_node)
    graph.add_node("respond", response_node)
    graph.add_node("human_review", review_node)

    graph.add_conditional_edges(
        START,
        sup.entry_branch,
        {
            "general_direct": "general_direct",
            "parallel_retrieve": "parallel_retrieve",
            "retrieve": "retrieve",
            "abstain_fast": "abstain_fast",
        },
    )
    graph.add_conditional_edges(
        "general_direct",
        sup.next_after_respond,
        {
            "human_review": "human_review",
            "__end__": END,
        },
    )
    graph.add_conditional_edges(
        "parallel_retrieve",
        sup.next_after_validation,
        {
            "analyze": "analyze",
            "abstain_fast": "abstain_fast",
            "respond": "respond",
            "__end__": END,
        },
    )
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
    graph.add_edge("abstain_fast", END)
    graph.add_edge("human_review", END)

    compiled, saver = compile_with_memory(graph, checkpointer=checkpointer or create_memory_checkpointer())
    return compiled, sup, saver


class MultiAgentMedicalRAG:
    """High-level controller executing checkpointed LangGraph workflows (parallel or sequential) + HITL."""

    def __init__(
        self,
        pipeline,
        max_steps: int = 6,
        memory: Optional[ThreadConversationMemory] = None,
        checkpointer=None,
        checkpoint_db_path: Optional[str] = None,
    ):
        self.pipeline = pipeline
        self.supervisor = SupervisorAgent(max_steps=max_steps)
        self.memory = memory or getattr(pipeline, "memory", None) or ThreadConversationMemory()
        saver = checkpointer
        if saver is None and checkpoint_db_path:
            saver = create_persistent_checkpointer(checkpoint_db_path)
        elif saver is None and os.getenv("APP_ENV", "").strip().lower() in ("prod", "production"):
            saver = create_persistent_checkpointer()
        self.app, self.supervisor, self.checkpointer = build_medical_workflow(
            pipeline=pipeline,
            supervisor=self.supervisor,
            checkpointer=saver,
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
        prompt_tokens = sum(int(t.get("prompt_tokens", 0)) for t in agent_trace)
        completion_tokens = sum(int(t.get("completion_tokens", 0)) for t in agent_trace)
        total_tokens = sum(int(t.get("tokens_used", 0)) for t in agent_trace) or (prompt_tokens + completion_tokens)
        retrieval_ms = sum(
            float(t.get("latency_ms", 0.0))
            for t in agent_trace
            if t.get("node") in ("retrieve", "parallel_retrieve")
        )
        analysis_ms = sum(
            float(t.get("latency_ms", 0.0))
            for t in agent_trace
            if t.get("node") in ("analyze", "general_direct")
        )
        supervisor_ms = sum(float(t.get("latency_ms", 0.0)) for t in agent_trace if t.get("node") == "supervisor")
        response_ms = sum(
            float(t.get("latency_ms", 0.0))
            for t in agent_trace
            if t.get("node") in ("respond", "abstain_fast")
        )
        b_lats = dict(values.get("branch_latencies_ms", {}))
        rerank_ms = float(b_lats.get("aggregate_rerank", 0.0))
        llm_gen_ms = sum(
            float(t.get("llm_generation_ms", t.get("latency_ms", 0.0)))
            for t in agent_trace
            if t.get("node") in ("analyze", "general_direct") and int(t.get("llm_calls", 0)) > 0
        )
        out_val_ms = sum(
            float(t.get("output_validation_ms", 0.0))
            for t in agent_trace
            if t.get("node") in ("analyze", "general_direct")
        ) + float(b_lats.get("evidence_validation", 0.0))
        hitl_pause_ms = sum(float(t.get("latency_ms", 0.0)) for t in agent_trace if t.get("node") == "human_review")
        hybrid_ret_ms = max(0.0, round(retrieval_ms - rerank_ms - float(b_lats.get("evidence_validation", 0.0)), 2))
        span_timings_ms = {
            "query_rewrite": round(supervisor_ms, 2),
            "hybrid_retrieval": round(hybrid_ret_ms, 2),
            "reranking": round(rerank_ms, 2),
            "llm_generation": round(llm_gen_ms, 2),
            "output_validation": round(out_val_ms, 2),
            "hitl_pause": round(hitl_pause_ms, 2),
        }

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

        agent_messages = list(values.get("agent_messages") or [])
        conflicts_detected = list(values.get("conflicts_detected") or [])
        contract_violations = list(values.get("contract_violations") or [])
        node_errors = list(values.get("node_errors") or [])
        coord_summary = CoordinationLedger.summarize(
            envelopes=agent_messages,
            node_errors=node_errors,
            conflicts_detected=conflicts_detected,
            contract_violations=contract_violations,
            evidence_sufficient=evidence_sufficient,
            access_denied=access_denied,
        )
        coordination_status = values.get("coordination_status") or coord_summary["coordination_status"]

        trace = {
            "multi_agent_rag": True,
            "checkpointed": True,
            "thread_id": thread_id,
            "correlation_id": values.get("correlation_id", ""),
            "original_query": raw_question,
            "resolved_query": resolved_question,
            "coreference_applied": bool(coref_info.get("coreference_applied", False)),
            "coreference_reason": coref_info.get("reason", ""),
            "task_type": values.get("task_type", ""),
            "execution_mode": values.get("execution_mode", "parallel"),
            "route_branch": values.get("route_branch", ""),
            "branch_latencies_ms": dict(values.get("branch_latencies_ms", {})),
            "parallel_wall_ms": float(values.get("parallel_wall_ms", 0.0)),
            "validation_report": dict(values.get("validation_report", {})),
            "node_errors": node_errors,
            "agent_messages": agent_messages,
            "conflicts_detected": conflicts_detected,
            "coordination_status": coordination_status,
            "contract_violations": contract_violations,
            "effective_confidence": coord_summary["effective_confidence"],
            "structured_output": values.get("structured_output"),
            "output_validation_errors": list(values.get("output_validation_errors") or []),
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
            "max_steps": int(values.get("max_steps", 6)),
            "agent_trace": agent_trace,
            "errors": list(values.get("errors", [])),
            "llm_calls": total_llm_calls,
            "tokens_used": total_tokens,
            "token_usage": {
                "input_tokens": prompt_tokens,
                "output_tokens": completion_tokens,
                "total_tokens": total_tokens,
            },
            "span_timings_ms": span_timings_ms,
            "supervisor_ms": round(supervisor_ms, 2),
            "retrieval_ms": round(retrieval_ms, 2),
            "analysis_ms": round(analysis_ms, 2),
            "response_ms": round(response_ms, 2),
            "rerank_ms": round(rerank_ms, 2),
            "llm_ms": round(llm_gen_ms, 2) if total_llm_calls > 0 else 0.0,
            "total_ms": total_ms,
            "mode": f"langgraph::{values.get('execution_mode', 'parallel')}::{values.get('route_branch', 'clinical')}",
            "num_chunks": len(docs),
        }
        self.pipeline.last_trace = trace

        return {
            "answer": answer,
            "proposed_summary": values.get("final_answer", ""),
            "sources": docs if (evidence_sufficient and docs) else [],
            "state": values,
            "trace": trace,
            "agent_trace": agent_trace,
            "evidence_sufficient": evidence_sufficient,
            "access_denied": access_denied,
            "thread_id": thread_id,
            "task_type": values.get("task_type", ""),
            "execution_mode": values.get("execution_mode", "parallel"),
            "route_branch": values.get("route_branch", ""),
            "branch_latencies_ms": dict(values.get("branch_latencies_ms", {})),
            "parallel_wall_ms": float(values.get("parallel_wall_ms", 0.0)),
            "node_errors": node_errors,
            "agent_messages": agent_messages,
            "conflicts_detected": conflicts_detected,
            "coordination_status": coordination_status,
            "contract_violations": contract_violations,
            "effective_confidence": coord_summary["effective_confidence"],
            "structured_output": values.get("structured_output"),
            "output_validation_errors": list(values.get("output_validation_errors") or []),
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
        execution_mode: str = "parallel",
    ) -> Dict[str, Any]:
        """Run Supervisor + Checkpointed LangGraph workflow (parallel or sequential) for *thread_id*."""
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
            execution_mode=execution_mode,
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
            if not packaged["pending_review"] and packaged["evidence_sufficient"] and packaged["patient_ids"]:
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
