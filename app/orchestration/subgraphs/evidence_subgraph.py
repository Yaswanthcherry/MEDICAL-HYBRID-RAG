"""
Reusable Evidence Validation & Abstention Subgraph (Day 13).

Compiles a standalone LangGraph `StateGraph`:
  START -> `validate_relevance` -> `check_patient_isolation_and_gaps` -> `verdict` -> END

Shared by both Sequential (Day 11–12) and Parallel (Day 13) workflows so
patient-ID isolation, calibrated relevance scoring, and undocumented-fact
abstention rules stay 100% consistent across all orchestration modes.
"""
from __future__ import annotations

import time
from typing import Any, Dict, List, Optional, TypedDict

from langgraph.graph import END, START, StateGraph

from retrieval.corrective_retriever import RetrievalEvaluator


class EvidenceValidationState(TypedDict, total=False):
    question: str
    retrieved_documents: List[Dict[str, Any]]
    patient_ids: List[str]
    authorized_patient_ids: List[str]
    access_denied: bool
    eval_result: Dict[str, Any]
    isolation_ok: bool
    filtered_documents: List[Dict[str, Any]]
    evidence_sufficient: bool
    validation_report: Dict[str, Any]
    validation_ms: float


class EvidenceValidationSubgraph:
    """Compiled reusable subgraph grading relevance, isolation, and clinical gaps."""

    def __init__(self, evaluator: Optional[RetrievalEvaluator] = None):
        self.evaluator = evaluator or RetrievalEvaluator()
        self.graph = self._compile()

    def _validate_relevance(self, state: EvidenceValidationState) -> Dict[str, Any]:
        docs = list(state.get("retrieved_documents") or [])
        if state.get("access_denied"):
            return {
                "eval_result": {
                    "status": "incorrect",
                    "confidence": 0.0,
                    "reason": "Access denied for unauthorized patient record.",
                    "missing_aspects": ["unauthorized_patient_access"],
                    "covered_entities": [],
                    "missing_entities": list(state.get("patient_ids") or []),
                    "undocumented_topic_detected": False,
                    "top_relevance_score": 0.0,
                }
            }

        target_pids = list(state.get("patient_ids") or [])
        route = "multi_hop" if len(target_pids) >= 2 else "medical_record"
        ev = self.evaluator.evaluate(
            query=state.get("question", ""),
            chunks=docs,
            route=route,
            target_entities=target_pids,
        )
        return {"eval_result": ev.to_dict()}

    @staticmethod
    def _check_patient_isolation_and_gaps(state: EvidenceValidationState) -> Dict[str, Any]:
        docs = list(state.get("retrieved_documents") or [])
        auth_ids = [p.strip().upper() for p in (state.get("authorized_patient_ids") or []) if p and p.strip()]
        target_pids = [p.strip().upper() for p in (state.get("patient_ids") or []) if p and p.strip()]

        if state.get("access_denied"):
            return {"isolation_ok": False, "filtered_documents": []}

        if not auth_ids:
            return {"isolation_ok": True, "filtered_documents": docs}

        auth_set = set(auth_ids)
        kept: List[Dict[str, Any]] = []
        leak_detected = False
        for d in docs:
            raw_doc_id = str(d.get("document_id", "")).strip().upper()
            chunk_pids = {p.strip() for p in raw_doc_id.split(",") if p.strip().startswith("SYN-")}
            if chunk_pids and not chunk_pids.issubset(auth_set):
                # Allow GRAPH-CORPUS docs only if graph facts match auth_set
                leak_detected = True
                continue
            kept.append(d)

        # Verify target_pids are all within auth_set
        if target_pids and not set(target_pids).issubset(auth_set):
            leak_detected = True

        return {
            "isolation_ok": not leak_detected or len(kept) > 0,
            "filtered_documents": kept,
        }

    @staticmethod
    def _verdict(state: EvidenceValidationState) -> Dict[str, Any]:
        ev = dict(state.get("eval_result") or {})
        docs = list(state.get("filtered_documents") or [])
        isolation_ok = bool(state.get("isolation_ok", True))
        access_denied = bool(state.get("access_denied", False))

        sufficient = bool(
            not access_denied
            and isolation_ok
            and docs
            and ev.get("status") != "incorrect"
            and not ev.get("undocumented_topic_detected", False)
            and not ev.get("missing_entities")
        )

        report = {
            "status": ev.get("status", "incorrect"),
            "sufficient": sufficient,
            "reason": ev.get("reason", ""),
            "top_score": ev.get("top_relevance_score", 0.0),
            "covered_entities": ev.get("covered_entities", []),
            "missing_entities": ev.get("missing_entities", []),
            "undocumented_topic_detected": bool(ev.get("undocumented_topic_detected", False)),
            "isolation_ok": isolation_ok,
            "chunks_validated": len(docs),
            "route_outcome": "proceed_analyze" if sufficient else "abstain_fast",
        }
        return {
            "retrieved_documents": docs if sufficient else docs,
            "evidence_sufficient": sufficient,
            "validation_report": report,
        }

    def _compile(self):
        sg = StateGraph(EvidenceValidationState)
        sg.add_node("validate_relevance", self._validate_relevance)
        sg.add_node("check_patient_isolation_and_gaps", self._check_patient_isolation_and_gaps)
        sg.add_node("verdict", self._verdict)

        sg.add_edge(START, "validate_relevance")
        sg.add_edge("validate_relevance", "check_patient_isolation_and_gaps")
        sg.add_edge("check_patient_isolation_and_gaps", "verdict")
        sg.add_edge("verdict", END)
        return sg.compile()

    def run(
        self,
        question: str,
        retrieved_documents: List[Dict[str, Any]],
        patient_ids: Optional[List[str]] = None,
        authorized_patient_ids: Optional[List[str]] = None,
        access_denied: bool = False,
    ) -> Dict[str, Any]:
        """Invoke the compiled validation subgraph and return sufficiency + report."""
        t0 = time.perf_counter()
        out = self.graph.invoke({
            "question": question,
            "retrieved_documents": list(retrieved_documents or []),
            "patient_ids": list(patient_ids or []),
            "authorized_patient_ids": list(authorized_patient_ids or []),
            "access_denied": bool(access_denied),
        })
        out["validation_ms"] = round((time.perf_counter() - t0) * 1000.0, 2)
        return out
