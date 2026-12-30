"""
Retrieval Agent for Day 11, Day 12 & Day 13 Multi-Agent LangGraph Orchestration.

Reuses Day 10 retrieval & graph tools (`hybrid_search_tool`, `graph_search_tool`)
with strict authorization & patient-ID isolation, short-circuiting cleanly on
unauthorized cross-patient requests, and delegating evidence validation to the
reusable Day 13 `EvidenceValidationSubgraph`.
"""
from __future__ import annotations

import time
from typing import Any, Dict, List, Optional

from orchestration.contracts import build_envelope
from orchestration.state import MedicalAgentState
from orchestration.subgraphs.evidence_subgraph import EvidenceValidationSubgraph
from retrieval.corrective_retriever import RetrievalEvaluator
from tools.retrieval_tools import graph_search_tool, hybrid_search_tool


class RetrievalAgent:
    """Specialized Retrieval + Evidence Verification node (sequential path)."""

    def __init__(
        self,
        pipeline,
        evaluator: Optional[RetrievalEvaluator] = None,
        evidence_subgraph: Optional[EvidenceValidationSubgraph] = None,
    ):
        self.pipeline = pipeline
        self.evaluator = evaluator or RetrievalEvaluator()
        self.evidence_subgraph = evidence_subgraph or EvidenceValidationSubgraph(evaluator=self.evaluator)

    @staticmethod
    def _dedup_docs(docs: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        seen = set()
        out: List[Dict[str, Any]] = []
        for d in docs:
            key = d.get("chunk_id") or (d.get("document_id", "") + "::" + d.get("text", "")[:120])
            if key not in seen:
                seen.add(key)
                out.append(d)
        return out

    def __call__(self, state: MedicalAgentState) -> Dict[str, Any]:
        """LangGraph node executing scoped retrieval and evidence verification."""
        t0 = time.perf_counter()
        question = state.get("question", "")
        single_pid = (state.get("patient_id") or "").strip().upper() or None
        authorized_pids: List[str] = [p.strip().upper() for p in (state.get("patient_ids") or []) if p]
        task_type = state.get("task_type", "single_patient_lookup")
        errors = list(state.get("errors", []))
        trace = list(state.get("agent_trace", []))
        steps = int(state.get("steps_executed", 1)) + 1

        # Hard authorization gate: never query vector/graph stores if access was denied
        if state.get("access_denied"):
            latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            trace.append({
                "step": steps,
                "agent_name": "Retrieval Agent",
                "node": "retrieve",
                "status": "blocked_unauthorized",
                "latency_ms": latency_ms,
                "llm_calls": 0,
                "tokens_used": 0,
                "tools_used": [],
                "input_summary": f"thread={state.get('thread_id')}, authorized={state.get('authorized_patient_ids')}",
                "output_summary": "Retrieval blocked due to unauthorized patient ID reference.",
            })
            return {
                "retrieved_documents": [],
                "evidence_sufficient": False,
                "agent_trace": trace,
                "errors": errors,
                "steps_executed": steps,
            }

        docs: List[Dict[str, Any]] = []
        tools_used: List[str] = []
        validation_report: Dict[str, Any] = {}
        conflicts: List[Dict[str, Any]] = []
        emitted_envelopes: List[Dict[str, Any]] = []
        emitted_violations: List[Dict[str, Any]] = []
        escalation_hitl = bool(state.get("require_human_review", False))
        corr_id = state.get("correlation_id") or None
        auth_scope = list(state.get("authorized_patient_ids") or [])

        try:
            # 1. Multi-patient comparison: iterate strictly over each validated ID in patient_ids
            if task_type == "multi_patient_comparison" and len(authorized_pids) >= 2:
                per_patient_docs: List[Dict[str, Any]] = []
                for pid in authorized_pids:
                    p_docs = hybrid_search_tool(
                        self.pipeline,
                        query=f"{pid} {question}",
                        top_k=4,
                        patient_id=pid,
                        authorized_patient_ids=auth_scope or authorized_pids,
                        use_reranker=True,
                    )
                    per_patient_docs.extend(p_docs)
                tools_used.append("hybrid_search_tool(per_patient)")

                g_res = graph_search_tool(
                    self.pipeline,
                    query=question,
                    patient_id=None,
                    authorized_patient_ids=auth_scope or authorized_pids or None,
                )
                if g_res.get("triggered"):
                    tools_used.append("graph_search_tool")
                    per_patient_docs = list(g_res.get("graph_documents", [])) + per_patient_docs

                docs = self._dedup_docs(per_patient_docs)

            # 2. Cross-patient relationship / organism / ranking query
            elif task_type == "graph_relationship":
                g_res = graph_search_tool(
                    self.pipeline,
                    query=question,
                    patient_id=single_pid,
                    authorized_patient_ids=auth_scope or None,
                )
                if g_res.get("triggered"):
                    tools_used.append("graph_search_tool")
                    docs.extend(g_res.get("graph_documents", []))

                h_docs = hybrid_search_tool(
                    self.pipeline,
                    query=question,
                    top_k=5,
                    patient_id=single_pid,
                    authorized_patient_ids=auth_scope or None,
                    use_reranker=True,
                )
                tools_used.append("hybrid_search_tool")
                docs = self._dedup_docs(docs + h_docs)

            # 3. Single-patient targeted lookup or general clinical lookup
            else:
                docs = hybrid_search_tool(
                    self.pipeline,
                    query=question,
                    top_k=5,
                    patient_id=single_pid,
                    authorized_patient_ids=auth_scope or None,
                    use_reranker=True,
                )
                tools_used.append("hybrid_search_tool")

            val_out = self.evidence_subgraph.run(
                question=question,
                retrieved_documents=docs,
                patient_ids=authorized_pids,
                authorized_patient_ids=auth_scope,
                access_denied=bool(state.get("access_denied")),
                correlation_id=corr_id,
            )
            docs = val_out.get("filtered_documents", docs)
            evidence_sufficient = bool(val_out.get("evidence_sufficient"))
            validation_report = val_out.get("validation_report", {})
            conflicts = list(val_out.get("conflicts_detected") or [])
            if val_out.get("require_human_review_escalation"):
                escalation_hitl = True
            if val_out.get("agent_envelope") is not None:
                emitted_envelopes.append(val_out["agent_envelope"])
            emitted_violations.extend(val_out.get("contract_violations") or [])

            eval_summary = (
                f"status={validation_report.get('status')}, sufficient={evidence_sufficient}, "
                f"undocumented_gap={validation_report.get('undocumented_topic_detected')}, "
                f"covered={validation_report.get('covered_entities')}, "
                f"conflicts={len(conflicts)}, top_score={validation_report.get('top_score', 0.0):.3f}"
            )
            status = "retrieved_sufficient" if evidence_sufficient else "retrieved_insufficient"

        except Exception as exc:
            evidence_sufficient = False
            errors.append(f"RetrievalAgent error: {type(exc).__name__}: {exc}")
            validation_report = {"status": "error", "reason": str(exc)}
            eval_summary = f"error={type(exc).__name__}"
            status = "error"

        ret_conf = float(validation_report.get("adjusted_confidence", validation_report.get("top_score", 0.0)) or 0.0)
        ret_env_status = (
            "failed"
            if status == "error"
            else ("abstained" if not evidence_sufficient else ("partial" if conflicts else "ok"))
        )
        ret_env, ret_viols = build_envelope(
            agent_name="RetrievalAgent",
            task_id="sequential_retrieve",
            status=ret_env_status,  # type: ignore[arg-type]
            result={
                "task_type": task_type,
                "tools_used": tools_used,
                "evidence_sufficient": evidence_sufficient,
                "doc_count": len(docs),
            },
            evidence=docs,
            errors=[{"message": e} for e in errors],
            confidence=min(1.0, max(0.0, ret_conf)),
            correlation_id=corr_id,
            authorized_patient_ids=auth_scope,
        )
        if ret_env is not None:
            emitted_envelopes.insert(0, ret_env)
        emitted_violations.extend(ret_viols)

        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        trace.append({
            "step": steps,
            "agent_name": "Retrieval Agent",
            "node": "retrieve",
            "status": status,
            "latency_ms": latency_ms,
            "llm_calls": 0,
            "tokens_used": 0,
            "tools_used": tools_used,
            "input_summary": f"task={task_type}, patient_ids={authorized_pids or ['unscoped']}",
            "output_summary": f"chunks={len(docs)} | {eval_summary}",
        })

        return {
            "retrieved_documents": docs,
            "evidence_sufficient": evidence_sufficient,
            "validation_report": validation_report,
            "conflicts_detected": conflicts,
            "require_human_review": escalation_hitl,
            "agent_messages": emitted_envelopes,
            "contract_violations": emitted_violations,
            "agent_trace": trace,
            "errors": errors,
            "steps_executed": steps,
        }
