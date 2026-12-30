"""
Day 10 Medical RAG Agent Controller.

Executes a strict bounded agentic loop:
  decide -> validate args -> execute tool -> evaluate evidence
  -> (at most 1 corrective retry / alternative tool call if needed)
  -> grounded answer generation or safe clinical abstention.

Hard safety & loop guards:
- max_retries <= 1
- max_tool_calls <= 2
- patient_id isolation preserved across retries & graph lookups
"""
from __future__ import annotations

import time
from typing import Any, Dict, List, Optional

from rag.prompt import build_prompt
from retrieval.adaptive_retriever import ADAPTIVE_ABSTENTION_FALLBACK, GENERAL_KNOWLEDGE_PROMPT
from retrieval.corrective_retriever import RetrievalEvaluator
from routing.query_router import QueryRouter
from tools.retrieval_tools import build_default_tools

from .agent_state import AgentState, create_initial_state
from .decision_engine import DecisionEngine
from .tool_registry import ToolRegistry


class MedicalRAGAgent:
    """Stateful Agentic RAG controller over modular retrieval & Neo4j/snapshot tools."""

    def __init__(
        self,
        pipeline,
        tool_registry: Optional[ToolRegistry] = None,
        evaluator: Optional[RetrievalEvaluator] = None,
        max_retries: int = 1,
        max_tool_calls: int = 2,
    ):
        self.pipeline = pipeline
        self.tool_registry = tool_registry or ToolRegistry(build_default_tools(pipeline))
        self.evaluator = evaluator or RetrievalEvaluator()
        self.router = QueryRouter(llm=None, use_llm_fallback=False)
        self.decision_engine = DecisionEngine(
            tool_registry=self.tool_registry,
            llm=getattr(pipeline, "llm", None),
            default_top_k=getattr(pipeline, "top_k", 5),
        )
        # Hard bounds prevent runaway tool loops
        self.max_retries = min(1, max(0, int(max_retries)))
        self.max_tool_calls = min(2, max(1, int(max_tool_calls)))

    def _sync_llm(self):
        if hasattr(self.pipeline, "_sync_llm"):
            self.pipeline._sync_llm()
        self.decision_engine.llm = self.pipeline.llm

    @staticmethod
    def _build_abstention_text(ev_dict: Dict[str, Any]) -> str:
        if ev_dict.get("undocumented_topic_detected"):
            return (
                f"{ADAPTIVE_ABSTENTION_FALLBACK} "
                "The retrieved patient record explicitly indicates that this clinical detail "
                "is not documented or not present in the available report."
            )
        missing = ev_dict.get("missing_aspects") or []
        detail = f" ({'; '.join(missing[:2])})" if missing else ""
        return f"{ADAPTIVE_ABSTENTION_FALLBACK}{detail}"

    def plan_and_retrieve(
        self,
        question: str,
        agent_mode: str = "rule",
        patient_id: Optional[str] = None,
        authorized_patient_ids: Optional[List[str]] = None,
    ) -> Dict[str, Any]:
        """Run decide -> execute -> verify -> optional single retry; return plan + prompt."""
        t0 = time.perf_counter()
        self._sync_llm()

        route_info = self.router.route(question)
        inferred_pid = patient_id
        if not inferred_pid and len(route_info.target_entities) == 1:
            inferred_pid = route_info.target_entities[0]

        state: AgentState = create_initial_state(
            question=question,
            patient_id=inferred_pid,
            max_retries=self.max_retries,
            max_tool_calls=self.max_tool_calls,
        )

        # Hard pre-tool ACL validation (never executes retrieval tools or retries on violation)
        if authorized_patient_ids is not None:
            auth_set = {p.strip().upper() for p in authorized_patient_ids if isinstance(p, str) and p.strip()}
            req_pids = set(route_info.target_entities)
            if inferred_pid:
                req_pids.add(inferred_pid.strip().upper())
            unauth = sorted(req_pids - auth_set) if auth_set else sorted(req_pids)
            if (not auth_set and req_pids) or unauth:
                state["abstained"] = True
                state["status"] = "access_denied"
                state["evidence"] = {"status": "incorrect", "reason": "Unauthorized patient scope."}
                total_plan_ms = round((time.perf_counter() - t0) * 1000.0, 2)
                trace = self._build_trace(
                    state=state,
                    route_info=route_info.to_dict(),
                    decision_ms=0.0,
                    retrieval_ms=0.0,
                    eval_ms=0.0,
                    retry_ms=0.0,
                    total_ms=total_plan_ms,
                    rewritten_query="",
                )
                return {
                    "state": state,
                    "prompt": "",
                    "sources": [],
                    "should_abstain": True,
                    "abstention_message": f"Access denied: unauthorized patient scope {unauth}.",
                    "retrieval_skipped": True,
                    "trace": trace,
                }

        # 1. Decision step
        t_dec0 = time.perf_counter()
        decision = self.decision_engine.decide(
            question=question,
            mode=agent_mode,
            patient_id=inferred_pid,
        )
        decision_ms = round((time.perf_counter() - t_dec0) * 1000.0, 2)

        state["selected_tool"] = decision.tool_name
        state["tool_arguments"] = dict(decision.arguments)
        state["decision_source"] = decision.source
        state["decision_reason"] = decision.reason
        state["fallback_triggered"] = decision.fallback_triggered

        # 2. Direct-answer bypass for general non-medical concepts
        if decision.tool_name == "direct_answer":
            state["retrieval_skipped"] = True
            state["status"] = "ready_direct"
            total_plan_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            trace = self._build_trace(
                state=state,
                route_info=route_info.to_dict(),
                decision_ms=decision_ms,
                retrieval_ms=0.0,
                eval_ms=0.0,
                retry_ms=0.0,
                total_ms=total_plan_ms,
                rewritten_query="",
            )
            self.pipeline.last_trace = trace
            return {
                "state": state,
                "prompt": GENERAL_KNOWLEDGE_PROMPT.format(query=question),
                "sources": [],
                "should_abstain": False,
                "abstention_message": "",
                "retrieval_skipped": True,
                "trace": trace,
            }

        # 3. Execute Primary Tool (#1) with optional caller ACL scoping
        t_ret0 = time.perf_counter()
        exec_args_1 = dict(decision.arguments)
        if authorized_patient_ids is not None:
            exec_args_1["authorized_patient_ids"] = list(authorized_patient_ids)
        exec_1 = self.tool_registry.execute(decision.tool_name, exec_args_1)
        state["tool_calls_made"].append(exec_1["record"])
        docs: List[Dict[str, Any]] = list(exec_1["documents"])
        acl_blocked = exec_1["record"].get("status") == "access_denied"

        # If graph_search ran cleanly, also retain supporting text context unless query is purely numeric ranking
        raw_1 = exec_1.get("raw_result")
        if (
            decision.tool_name == "graph_search"
            and isinstance(raw_1, dict)
            and len(state["tool_calls_made"]) < state["max_tool_calls"]
            and not raw_1.get("intent", {}).get("mentions_trap")
        ):
            pass  # Check evaluator first before consuming second tool budget!

        retrieval_ms = round((time.perf_counter() - t_ret0) * 1000.0, 2)

        # 4. Evaluate retrieved evidence
        t_ev0 = time.perf_counter()
        ev1 = self.evaluator.evaluate(
            query=question,
            chunks=docs,
            route=route_info.route,
            target_entities=route_info.target_entities,
        )
        eval_ms = round((time.perf_counter() - t_ev0) * 1000.0, 2)
        state["evidence"] = ev1.to_dict()
        state["retrieved_documents"] = docs

        # 5. Bounded single corrective retry / complementary tool fallback (never retries ACL denials)
        retry_ms = 0.0
        rewritten_query = ""
        final_eval = ev1
        if (
            not acl_blocked
            and ev1.status in ("ambiguous", "incorrect")
            and state["retry_count"] < state["max_retries"]
            and len(state["tool_calls_made"]) < state["max_tool_calls"]
        ):
            t_r0 = time.perf_counter()
            state["retry_count"] += 1

            rw_out = self.pipeline.query_rewriter.rewrite(question)
            rewritten_query = rw_out.get("rewritten_query", question) or question
            if ev1.missing_entities:
                rewritten_query = f"{rewritten_query} {' '.join(ev1.missing_entities)}".strip()

            # Escalate to hybrid_search (broader top_k=8) if primary wasn't hybrid, or re-run hybrid with rewrite
            fallback_tool = "hybrid_search"
            fallback_args: Dict[str, Any] = {
                "query": rewritten_query,
                "top_k": 8,
                "patient_id": inferred_pid if not ev1.missing_entities else None,
            }
            if authorized_patient_ids is not None:
                fallback_args["authorized_patient_ids"] = list(authorized_patient_ids)

            exec_2 = self.tool_registry.execute(fallback_tool, fallback_args)
            state["tool_calls_made"].append(exec_2["record"])
            retry_docs = list(exec_2["documents"])

            if route_info.route == "multi_hop" and docs and retry_docs:
                merged: List[Dict[str, Any]] = []
                seen = set()
                for d in docs + retry_docs:
                    key = d.get("chunk_id") or d.get("text", "")[:120]
                    if key not in seen:
                        seen.add(key)
                        merged.append(d)
                candidate_docs = merged[:10]
            elif decision.tool_name == "graph_search" and docs and retry_docs:
                candidate_docs = docs + retry_docs[:4]
            else:
                candidate_docs = retry_docs if retry_docs else docs

            ev2 = self.evaluator.evaluate(
                query=question,
                chunks=candidate_docs,
                route=route_info.route,
                target_entities=route_info.target_entities,
            )
            if (
                ev2.status == "ambiguous"
                and not ev2.undocumented_topic_detected
                and rewritten_query.lower() != question.lower()
            ):
                ev2_rw = self.evaluator.evaluate(
                    query=rewritten_query,
                    chunks=candidate_docs,
                    route=route_info.route,
                    target_entities=route_info.target_entities,
                )
                if ev2_rw.status == "correct":
                    ev2 = ev2_rw

            if ev2.undocumented_topic_detected:
                from retrieval.corrective_retriever import EvidenceEvaluation
                ev2 = EvidenceEvaluation(
                    status="incorrect",
                    confidence=ev2.confidence,
                    reason=(
                        "Confirmed after corrective retry tool call: the indexed clinical record "
                        "explicitly indicates this detail is not documented or not present."
                    ),
                    missing_aspects=ev2.missing_aspects,
                    covered_entities=ev2.covered_entities,
                    missing_entities=ev2.missing_entities,
                    undocumented_topic_detected=True,
                    top_relevance_score=ev2.top_relevance_score,
                )

            docs = candidate_docs
            final_eval = ev2
            state["retrieved_documents"] = docs
            state["evidence"] = final_eval.to_dict()
            retry_ms = round((time.perf_counter() - t_r0) * 1000.0, 2)

        should_abstain = final_eval.status == "incorrect"
        state["abstained"] = should_abstain
        state["status"] = "abstained" if should_abstain else "ready_to_answer"

        abstention_msg = self._build_abstention_text(final_eval.to_dict()) if should_abstain else ""
        citation_docs = docs if (should_abstain and final_eval.undocumented_topic_detected) else ([] if should_abstain else docs)
        prompt = "" if should_abstain else build_prompt(question, citation_docs)

        total_plan_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        trace = self._build_trace(
            state=state,
            route_info=route_info.to_dict(),
            decision_ms=decision_ms,
            retrieval_ms=retrieval_ms,
            eval_ms=eval_ms,
            retry_ms=retry_ms,
            total_ms=total_plan_ms,
            rewritten_query=rewritten_query,
            initial_eval_status=ev1.status,
            final_eval_status=final_eval.status,
        )
        self.pipeline.last_trace = trace

        return {
            "state": state,
            "prompt": prompt,
            "sources": citation_docs,
            "should_abstain": should_abstain,
            "abstention_message": abstention_msg,
            "retrieval_skipped": False,
            "trace": trace,
        }

    @staticmethod
    def _build_trace(
        state: AgentState,
        route_info: Dict[str, Any],
        decision_ms: float,
        retrieval_ms: float,
        eval_ms: float,
        retry_ms: float,
        total_ms: float,
        rewritten_query: str,
        initial_eval_status: str = "skipped",
        final_eval_status: str = "skipped",
    ) -> Dict[str, Any]:
        return {
            "agentic_rag": True,
            "original_query": state["question"],
            "patient_id_scope": state.get("patient_id"),
            "selected_route": route_info.get("route"),
            "selected_tool": state.get("selected_tool"),
            "tool_arguments": state.get("tool_arguments"),
            "decision_source": state.get("decision_source"),
            "decision_reason": state.get("decision_reason"),
            "fallback_triggered": state.get("fallback_triggered", False),
            "tool_calls_made": list(state.get("tool_calls_made", [])),
            "tool_call_count": len(state.get("tool_calls_made", [])),
            "retry_count": state.get("retry_count", 0),
            "max_retries": state.get("max_retries", 1),
            "max_tool_calls": state.get("max_tool_calls", 2),
            "rewritten_query": rewritten_query,
            "initial_eval_status": initial_eval_status,
            "final_eval_status": final_eval_status,
            "evidence": state.get("evidence", {}),
            "retrieval_skipped": state.get("retrieval_skipped", False),
            "should_abstain": state.get("abstained", False),
            "abstained_no_context": state.get("abstained", False),
            "decision_ms": decision_ms,
            "retrieval_ms": retrieval_ms,
            "evaluation_ms": eval_ms,
            "retry_ms": retry_ms,
            "rerank_ms": 0.0,
            "llm_ms": 0.0,
            "total_ms": total_ms,
            "mode": f"agentic::{state.get('decision_source', 'rule')}::{state.get('selected_tool', '')}",
            "num_chunks": len(state.get("retrieved_documents", [])),
        }

    def run(
        self,
        question: str,
        agent_mode: str = "rule",
        patient_id: Optional[str] = None,
        authorized_patient_ids: Optional[List[str]] = None,
    ) -> Dict[str, Any]:
        """Execute end-to-end Agentic RAG returning answer, sources, state, and trace."""
        t0 = time.perf_counter()
        plan = self.plan_and_retrieve(
            question=question,
            agent_mode=agent_mode,
            patient_id=patient_id,
            authorized_patient_ids=authorized_patient_ids,
        )
        state: AgentState = plan["state"]
        trace = plan["trace"]

        t_llm0 = time.perf_counter()
        if plan["should_abstain"]:
            answer = plan["abstention_message"]
            llm_ms = 0.0
            state["status"] = "abstained"
        elif getattr(self.pipeline, "llm", None) is not None:
            answer = self.pipeline.generate(plan["prompt"])
            llm_ms = round((time.perf_counter() - t_llm0) * 1000.0, 2)
            state["status"] = "answered"
        else:
            answer = "[LLM not configured] Prompt ready:\n\n" + plan["prompt"]
            llm_ms = 0.0
            state["status"] = "prompt_preview"

        state["answer"] = answer
        total_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        trace["llm_ms"] = llm_ms
        trace["total_ms"] = total_ms

        return {
            "answer": answer,
            "sources": plan["sources"],
            "state": state,
            "trace": trace,
            "selected_tool": state.get("selected_tool"),
            "tool_calls_made": state.get("tool_calls_made", []),
            "retry_count": state.get("retry_count", 0),
            "abstained": plan["should_abstain"],
        }
