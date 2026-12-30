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

from orchestration.conflict_resolver import ConflictResolver
from orchestration.contracts import build_envelope, verify_grounded_evidence
from retrieval.corrective_retriever import RetrievalEvaluator


class EvidenceValidationState(TypedDict, total=False):
    question: str
    retrieved_documents: List[Dict[str, Any]]
    patient_ids: List[str]
    authorized_patient_ids: List[str]
    access_denied: bool
    correlation_id: str
    eval_result: Dict[str, Any]
    isolation_ok: bool
    filtered_documents: List[Dict[str, Any]]
    evidence_sufficient: bool
    conflicts_detected: List[Dict[str, Any]]
    conflict_warning: str
    require_human_review_escalation: bool
    adjusted_confidence: float
    validation_report: Dict[str, Any]
    agent_envelope: Optional[Dict[str, Any]]
    contract_violations: List[Dict[str, Any]]
    validation_ms: float


class EvidenceValidationSubgraph:
    """Compiled reusable subgraph grading relevance, isolation, clinical gaps & conflicts."""

    def __init__(
        self,
        evaluator: Optional[RetrievalEvaluator] = None,
        conflict_resolver: Optional[ConflictResolver] = None,
    ):
        self.evaluator = evaluator or RetrievalEvaluator()
        self.conflict_resolver = conflict_resolver or ConflictResolver()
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
            "isolation_ok": not leak_detected,
            "filtered_documents": kept,
        }

    def _verdict(self, state: EvidenceValidationState) -> Dict[str, Any]:
        ev = dict(state.get("eval_result") or {})
        docs = list(state.get("filtered_documents") or [])
        isolation_ok = bool(state.get("isolation_ok", True))
        access_denied = bool(state.get("access_denied", False))
        auth_scope = list(state.get("authorized_patient_ids") or [])

        grounding = verify_grounded_evidence(
            docs,
            authorized_patient_ids=auth_scope if auth_scope else None,
        )
        hard_mismatch = any(
            m.get("type") in ("chunk_report_id_mismatch", "unknown_report_id")
            for m in grounding.get("mismatches", [])
        )

        sufficient = bool(
            not access_denied
            and isolation_ok
            and docs
            and not grounding.get("acl_violations")
            and not hard_mismatch
            and ev.get("status") != "incorrect"
            and not ev.get("undocumented_topic_detected", False)
            and not ev.get("missing_entities")
        )

        top_score = max(0.0, min(1.0, float(ev.get("top_relevance_score", 0.0) or 0.0)))
        if sufficient:
            conflict_res = self.conflict_resolver.detect_and_resolve(
                evidence_docs=docs,
                base_confidence=top_score,
            )
        else:
            conflict_res = {
                "has_conflicts": False,
                "conflicts_detected": [],
                "adjusted_confidence": 0.0 if access_denied else min(0.45, top_score),
                "require_human_review_escalation": False,
                "conflict_warning": "",
            }

        conflicts = list(conflict_res.get("conflicts_detected") or [])
        adj_conf = float(conflict_res.get("adjusted_confidence", top_score))
        env_status = "abstained" if not sufficient else ("partial" if conflicts else "ok")

        envelope, violations = build_envelope(
            agent_name="EvidenceValidationSubgraph",
            task_id="evidence_validation",
            status=env_status,
            result={
                "evidence_sufficient": sufficient,
                "validation_status": ev.get("status", "incorrect"),
                "conflict_count": len(conflicts),
                "require_human_review_escalation": bool(conflict_res.get("require_human_review_escalation", False)),
            },
            evidence=docs,
            errors=[],
            confidence=adj_conf,
            correlation_id=state.get("correlation_id"),
            authorized_patient_ids=auth_scope,
        )

        report = {
            "status": ev.get("status", "incorrect"),
            "sufficient": sufficient,
            "reason": ev.get("reason", ""),
            "top_score": top_score,
            "adjusted_confidence": adj_conf,
            "covered_entities": ev.get("covered_entities", []),
            "missing_entities": ev.get("missing_entities", []),
            "undocumented_topic_detected": bool(ev.get("undocumented_topic_detected", False)),
            "isolation_ok": isolation_ok,
            "grounding_verification": {
                "verified": grounding["verified"],
                "items_checked": grounding["items_checked"],
                "mismatches": grounding["mismatches"],
                "acl_violations": grounding["acl_violations"],
            },
            "chunks_validated": len(docs),
            "conflicts_detected": conflicts,
            "conflict_warning": conflict_res.get("conflict_warning", ""),
            "require_human_review_escalation": bool(conflict_res.get("require_human_review_escalation", False)),
            "route_outcome": "proceed_analyze" if sufficient else "abstain_fast",
        }
        return {
            "retrieved_documents": docs,
            "evidence_sufficient": sufficient,
            "conflicts_detected": conflicts,
            "conflict_warning": conflict_res.get("conflict_warning", ""),
            "require_human_review_escalation": bool(conflict_res.get("require_human_review_escalation", False)),
            "adjusted_confidence": adj_conf,
            "validation_report": report,
            "agent_envelope": envelope,
            "contract_violations": violations,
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
        correlation_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Invoke the compiled validation subgraph and return sufficiency, conflicts & report."""
        t0 = time.perf_counter()
        out = self.graph.invoke({
            "question": question,
            "retrieved_documents": list(retrieved_documents or []),
            "patient_ids": list(patient_ids or []),
            "authorized_patient_ids": list(authorized_patient_ids or []),
            "access_denied": bool(access_denied),
            "correlation_id": correlation_id or "",
        })
        out["validation_ms"] = round((time.perf_counter() - t0) * 1000.0, 2)
        return out
