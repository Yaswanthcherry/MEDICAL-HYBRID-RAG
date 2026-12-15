"""
Supervisor Agent for Day 11 & Day 12 LangGraph Multi-Agent Orchestration.

Authorizes validated patient IDs against `authorized_patient_ids`, determines task type,
supports thread-scoped context & HITL configuration, and enforces deterministic routing
(`retrieve` -> `analyze` -> `respond` -> optional `human_review` -> END) within `max_steps=5`.
"""
from __future__ import annotations

import re
import time
from typing import Any, Dict, List, Optional

from graph.graph_retriever import GraphRetriever
from orchestration.state import MedicalAgentState, create_initial_medical_state
from routing.query_router import QueryRouter

_VALID_PID_RE = re.compile(r"^SYN-\d{3}$", re.IGNORECASE)


class SupervisorAgent:
    """Deterministic supervisor managing authorization, routing, and step caps."""

    def __init__(self, max_steps: int = 5):
        self.max_steps = min(5, max(1, int(max_steps)))
        self._router = QueryRouter(llm=None, use_llm_fallback=False)
        self._graph_analyzer = GraphRetriever()

    def plan_initial_state(
        self,
        question: str,
        raw_question: Optional[str] = None,
        thread_id: str = "default",
        explicit_patient_id: Optional[str] = None,
        inherited_patient_ids: Optional[List[str]] = None,
        authorized_patient_ids: Optional[List[str]] = None,
        require_human_review: bool = False,
        access_denied: bool = False,
        access_denied_reason: str = "",
    ) -> MedicalAgentState:
        """Authorize patient scope, determine task_type, and initialize bounded state."""
        t0 = time.perf_counter()
        cleaned_q = (question or "").strip()
        raw_q = (raw_question or cleaned_q).strip()

        extracted_ids = [
            pid.upper()
            for pid in self._router.extract_target_entities(cleaned_q)
            if _VALID_PID_RE.match(pid)
        ]

        # Combine explicit + coreference-inherited IDs within authorization constraints
        candidate_ids: List[str] = list(extracted_ids)
        for pid in inherited_patient_ids or []:
            up = pid.strip().upper()
            if _VALID_PID_RE.match(up) and up not in candidate_ids:
                candidate_ids.append(up)
        if explicit_patient_id and _VALID_PID_RE.match(explicit_patient_id.strip()):
            ep = explicit_patient_id.strip().upper()
            if ep not in candidate_ids:
                candidate_ids.append(ep)

        auth_list = (
            [p.strip().upper() for p in authorized_patient_ids if _VALID_PID_RE.match(p.strip())]
            if authorized_patient_ids is not None
            else None
        )

        denied = bool(access_denied)
        errors: List[str] = []
        if auth_list is not None:
            unauthorized = [p for p in candidate_ids if p not in auth_list]
            if unauthorized:
                denied = True
                errors.append(
                    access_denied_reason
                    or f"Unauthorized patient ID access blocked: {unauthorized} not in {auth_list}."
                )
            scoped_ids = [p for p in candidate_ids if p in auth_list]
        else:
            scoped_ids = candidate_ids

        if denied and access_denied_reason and access_denied_reason not in errors:
            errors.append(access_denied_reason)

        g_intent = self._graph_analyzer.analyze_query(cleaned_q)
        if len(scoped_ids) >= 2 or g_intent["is_comparison"]:
            task_type = "multi_patient_comparison"
        elif g_intent["is_ranking"] or g_intent["is_organism"] or g_intent["is_medication"]:
            task_type = "graph_relationship"
        elif len(scoped_ids) == 1:
            task_type = "single_patient_lookup"
        else:
            task_type = "general_medical"

        single_pid = scoped_ids[0] if len(scoped_ids) == 1 else ""
        state = create_initial_medical_state(
            question=cleaned_q,
            raw_question=raw_q,
            thread_id=thread_id,
            patient_id=single_pid,
            patient_ids=scoped_ids,
            authorized_patient_ids=auth_list if auth_list is not None else scoped_ids,
            task_type=task_type,
            require_human_review=require_human_review,
            access_denied=denied,
            max_steps=self.max_steps,
        )
        if errors:
            state["errors"] = errors

        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        state["steps_executed"] = 1
        state["agent_trace"].append({
            "step": 1,
            "agent_name": "Supervisor",
            "node": "supervisor",
            "status": "access_denied" if denied else "routed",
            "latency_ms": latency_ms,
            "llm_calls": 0,
            "tokens_used": 0,
            "input_summary": f"thread={thread_id}, raw={raw_q[:65]}",
            "output_summary": (
                f"access_denied={denied}, task_type={task_type}, "
                f"patient_ids={scoped_ids}, require_hitl={require_human_review}"
            ),
            "next_node": "retrieve",
        })
        return state

    def next_after_retrieve(self, state: MedicalAgentState) -> str:
        """Route deterministically from Retrieval Agent -> Analysis Agent."""
        steps = int(state.get("steps_executed", 0))
        cap = int(state.get("max_steps", self.max_steps))
        seen = {t.get("node") for t in state.get("agent_trace", [])}
        if steps >= cap or "analyze" in seen:
            return "respond" if "respond" not in seen else "__end__"
        return "analyze"

    def next_after_analyze(self, state: MedicalAgentState) -> str:
        """Route deterministically from Analysis Agent -> Response Agent."""
        seen = {t.get("node") for t in state.get("agent_trace", [])}
        if "respond" in seen:
            return "__end__"
        return "respond"

    def next_after_respond(self, state: MedicalAgentState) -> str:
        """Route to `human_review` when require_human_review=True (unless access denied)."""
        seen = {t.get("node") for t in state.get("agent_trace", [])}
        if state.get("require_human_review") and not state.get("access_denied") and "human_review" not in seen:
            return "human_review"
        return "__end__"
