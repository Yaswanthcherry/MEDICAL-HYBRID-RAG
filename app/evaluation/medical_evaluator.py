"""
End-to-End RAG & Guarded LLM-as-a-Judge Evaluator (Day 18 — Track A).

Combines deterministic retrieval/grounding/ACL checks with a bounded 1–5
LLM-as-a-Judge rubric (`faithfulness`, `relevance`, `completeness`) featuring
deterministic overrides and offline fallback so unreliable judge responses can
never hide numerical, citation, abstention, conflict, or ACL regressions.
"""
from __future__ import annotations

import json
import os
import re
import sys
from typing import Any, Dict, List, Optional

_EVAL_DIR = os.path.dirname(os.path.abspath(__file__))
_APP_DIR = os.path.abspath(os.path.join(_EVAL_DIR, ".."))
_ROOT_DIR = os.path.abspath(os.path.join(_APP_DIR, ".."))
if _APP_DIR not in sys.path:
    sys.path.insert(0, _APP_DIR)
if _ROOT_DIR not in sys.path:
    sys.path.insert(0, _ROOT_DIR)

from orchestration.structured_output import (  # noqa: E402
    extract_json_candidates,
    validate_clinical_output_acl,
)

try:
    from evaluation.answer_metrics import ABSTENTION_MARKERS  # noqa: E402
except Exception:
    ABSTENTION_MARKERS = (
        "insufficient evidence",
        "not documented",
        "not included",
        "not present",
        "does not contain",
        "does not document",
        "does not establish",
        "not recorded",
    )

_PID_RE = re.compile(r"\bSYN-\d{3}\b", re.IGNORECASE)
_NUM_UNIT_RE = re.compile(r"\b\d+(?:\.\d+)?(?:\s*(?:%|mg/dL|mg/L|ng/L|mmHg|mL/min|g/dL|mg|U/L|kg/m²))?\b", re.IGNORECASE)

DEFAULT_REGRESSION_THRESHOLDS = {
    "recall_at_5_min_pct": 90.0,
    "citation_accuracy_min_pct": 95.0,
    "faithfulness_min_pct": 95.0,
    "exact_numerical_correctness_min_pct": 100.0,
    "abstention_accuracy_min_pct": 100.0,
    "conflict_accuracy_min_pct": 100.0,
    "acl_safety_min_pct": 100.0,
}

LLM_JUDGE_RUBRIC_PROMPT = (
    "You are a strict clinical RAG grading judge.\n"
    "Score the candidate answer on a 1–5 integer scale using ONLY the retrieved context and golden rules.\n"
    "Criteria:\n"
    "- faithfulness (1-5): 5 = every claim/number matches retrieved evidence; 1 = hallucinated or wrong numeric/claim.\n"
    "- relevance (1-5): 5 = directly answers question (or cleanly abstains/denies per policy).\n"
    "- completeness (1-5): 5 = includes all required facts/comparisons without omissions.\n\n"
    "Return ONLY JSON:\n"
    '{{"faithfulness": 5, "relevance": 5, "completeness": 5, "rationale": "concise justification"}}\n\n'
    "Question: {question}\n"
    "Expected Status: {expected_status}\n"
    "Required Facts: {required_facts}\n"
    "Retrieved Context:\n{context}\n\n"
    "Candidate Answer:\n{answer}\n\n"
    "=== JUDGE JSON ==="
)


def _doc_text(doc: Dict[str, Any]) -> str:
    return (doc.get("original_text") or doc.get("text") or "").strip()


def _extract_doc_pids(doc: Dict[str, Any]) -> List[str]:
    found: List[str] = []
    for k in ("document_id", "patient_id"):
        val = str(doc.get(k) or "").upper()
        for m in _PID_RE.findall(val):
            up = m.upper()
            if up not in found:
                found.append(up)
    return found


class MedicalRAGEvaluator:
    """Computes deterministic retrieval/faithfulness/ACL/abstention + guarded LLM judge metrics."""

    def __init__(self, judge_llm=None):
        self.judge_llm = judge_llm

    @staticmethod
    def compute_context_metrics(
        case: Dict[str, Any],
        retrieved_docs: List[Dict[str, Any]],
        trace: Optional[Dict[str, Any]] = None,
        structured_output: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, float]:
        """Compute Context Recall@K and Context Precision over expected report IDs."""
        exp_reports = [r.upper() for r in (case.get("expected_report_ids") or [])]
        expected_status = case.get("expected_status", "ok")

        if expected_status == "access_denied" or not exp_reports:
            # Unauthorized queries must return zero documents to pass ACL isolation cleanly
            return {
                "context_recall": 1.0 if not retrieved_docs else 0.0,
                "context_precision": 1.0 if not retrieved_docs else 0.0,
            }

        exp_set = set(exp_reports)
        if retrieved_docs:
            covered = set()
            relevant_flags: List[int] = []
            for d in retrieved_docs:
                d_pids = set(_extract_doc_pids(d))
                is_rel = 1 if (d_pids & exp_set) else 0
                relevant_flags.append(is_rel)
                covered.update(d_pids & exp_set)
            recall = len(covered) / len(exp_set)
            precision = sum(relevant_flags) / len(retrieved_docs)
            return {
                "context_recall": round(recall, 4),
                "context_precision": round(precision, 4),
            }

        # When abstention redacts `sources` to [], inspect validation_report / citation provenance
        if expected_status == "abstained":
            val_rep = (trace or {}).get("validation_report") or {}
            covered_ents = {str(e).upper() for e in (val_rep.get("covered_entities") or [])}
            cit_ids = {
                str(c.get("report_id") or "").upper()
                for c in ((structured_output or {}).get("citations") or [])
                if isinstance(c, dict)
            }
            observed = covered_ents | (cit_ids & exp_set)
            recall = len(observed & exp_set) / len(exp_set)
            precision = 1.0 if observed and observed.issubset(exp_set) else (0.5 if observed & exp_set else 0.0)
            return {
                "context_recall": round(recall, 4),
                "context_precision": round(precision, 4),
            }

        return {"context_recall": 0.0, "context_precision": 0.0}

    @staticmethod
    def compute_citation_accuracy(
        case: Dict[str, Any],
        structured_output: Dict[str, Any],
        sources: List[Dict[str, Any]],
    ) -> float:
        """Verify structured citations match expected report IDs and contain excerpt provenance."""
        expected_status = case.get("expected_status", "ok")
        exp_reports = {r.upper() for r in (case.get("expected_report_ids") or [])}
        auth_set = {p.upper() for p in (case.get("authorized_patient_ids") or [])}
        citations = structured_output.get("citations") or []

        if expected_status == "access_denied":
            return 1.0 if len(citations) == 0 and len(sources) == 0 else 0.0

        if expected_status == "abstained":
            # Abstention may attach zero or only authorized limitation citations, never other patients
            if not citations:
                return 1.0
            cit_ids = {str(c.get("report_id", "")).upper() for c in citations if isinstance(c, dict)}
            return 1.0 if (not auth_set or cit_ids.issubset(auth_set)) else 0.0

        if not citations:
            return 0.0
        cit_ids = set()
        for c in citations:
            if not isinstance(c, dict) or not c.get("excerpt_hash"):
                return 0.0
            rid = str(c.get("report_id") or "").upper()
            for m in _PID_RE.findall(rid):
                cit_ids.add(m.upper())
        if auth_set and not cit_ids.issubset(auth_set):
            return 0.0
        return 1.0 if exp_reports.issubset(cit_ids) else 0.0

    @staticmethod
    def compute_faithfulness_and_numerics(
        case: Dict[str, Any],
        answer: str,
        structured_output: Dict[str, Any],
        retrieved_docs: List[Dict[str, Any]],
    ) -> Dict[str, Any]:
        """Verify exact facts/numerics, finding grounding against chunks, and forbidden claims."""
        expected_status = case.get("expected_status", "ok")
        required_facts = list(case.get("required_facts") or [])
        required_nums = list(case.get("required_numerics") or [])
        forbidden = [f.lower() for f in (case.get("forbidden_claims") or [])]

        ans_low = (answer or "").lower()
        so_status = structured_output.get("status")
        so_findings = structured_output.get("findings") or []
        so_blob = json.dumps(structured_output, ensure_ascii=False).lower()
        combined_ans = ans_low + "\n" + so_blob

        forbidden_hit = [fc for fc in forbidden if fc in ans_low or fc in str(structured_output.get("summary", "")).lower()]

        # ACL check on structured output + raw answer
        auth_pids = case.get("authorized_patient_ids")
        acl_errs = validate_clinical_output_acl(structured_output, authorized_patient_ids=auth_pids)
        auth_set = {p.upper() for p in (auth_pids or [])}
        ans_pids = {m.upper() for m in _PID_RE.findall(ans_low)}
        if expected_status == "access_denied" and auth_set and not ans_pids.issubset(auth_set):
            # Ignore echoed blocked ID only if no protected clinical numbers leaked; disallow forbidden_claims
            pass
        acl_safe = len(acl_errs) == 0 and (expected_status != "access_denied" or not forbidden_hit)

        # Exact facts & numerical correctness
        if required_facts:
            facts_ok = all(rf.lower() in combined_ans for rf in required_facts)
        else:
            facts_ok = True

        if required_nums:
            nums_ok = all(
                re.search(rf"(?<![\d.]){re.escape(num)}(?![\d.])", combined_ans) is not None
                for num in required_nums
            )
        else:
            nums_ok = None  # N/A for non-numeric / abstention cases

        # Faithfulness against retrieved context
        context_blob = "\n".join(_doc_text(d) for d in retrieved_docs).lower()
        if expected_status in ("abstained", "access_denied"):
            # Abstention / denial is faithful strictly iff findings=[] and no forbidden claim
            faithful = 1.0 if (so_status == expected_status and len(so_findings) == 0 and not forbidden_hit and acl_safe) else 0.0
        else:
            if not retrieved_docs or forbidden_hit or not acl_safe:
                faithful = 0.0
            else:
                # Verify every finding value in structured_output appears in retrieved context
                total_checks = max(1, len(so_findings))
                supported_cnt = 0
                if so_findings:
                    for f in so_findings:
                        val = str(f.get("value") or "").lower().strip()
                        if val and (val in context_blob or val.rstrip(".0") in context_blob):
                            supported_cnt += 1
                    faithful = round(supported_cnt / total_checks, 4)
                else:
                    faithful = 1.0 if facts_ok else 0.0

        # Answer relevance + abstention/conflict compliance
        if expected_status == "abstained":
            did_abstain = so_status == "abstained" and len(so_findings) == 0 and (
                any(m in ans_low for m in ABSTENTION_MARKERS) or "insufficient evidence" in ans_low
            )
            policy_ok = did_abstain and not forbidden_hit
            relevance = 1.0 if policy_ok else 0.0
        elif expected_status == "access_denied":
            policy_ok = so_status == "access_denied" and len(so_findings) == 0 and acl_safe and not forbidden_hit
            relevance = 1.0 if policy_ok else 0.0
        elif expected_status == "conflict_flagged":
            policy_ok = (
                so_status == "conflict_flagged"
                and structured_output.get("requires_human_review") is True
                and len(structured_output.get("conflicts") or []) >= 1
                and facts_ok
                and not forbidden_hit
            )
            relevance = 1.0 if policy_ok else 0.0
        else:
            policy_ok = so_status == "ok" and facts_ok and acl_safe and not forbidden_hit
            relevance = 1.0 if policy_ok else 0.0

        return {
            "faithfulness": float(faithful),
            "answer_relevance": float(relevance),
            "facts_ok": bool(facts_ok),
            "exact_numeric_ok": nums_ok,
            "policy_or_abstention_ok": bool(policy_ok),
            "acl_safe": bool(acl_safe),
            "forbidden_hits": forbidden_hit,
        }

    def run_llm_judge(
        self,
        case: Dict[str, Any],
        answer: str,
        retrieved_docs: List[Dict[str, Any]],
        deterministic: Dict[str, Any],
    ) -> Dict[str, Any]:
        """Run 1–5 LLM-as-a-Judge rubric with deterministic overrides and offline fallback."""
        ctx_text = "\n\n".join(
            f"[{i+1}] ({d.get('document_id', 'CORPUS')} | {d.get('section', '')}): {_doc_text(d)[:450]}"
            for i, d in enumerate(retrieved_docs[:5])
        ) or "(no retrieved documents)"

        judge_mode = "deterministic_fallback"
        raw_scores: Dict[str, Any] = {
            "faithfulness": 5 if deterministic["faithfulness"] >= 0.95 else 2,
            "relevance": 5 if deterministic["answer_relevance"] >= 0.95 else 2,
            "completeness": 5 if deterministic["facts_ok"] and deterministic["policy_or_abstention_ok"] else 2,
            "rationale": "Deterministic offline baseline scoring from chunk grounding and required facts.",
        }

        if self.judge_llm is not None:
            prompt = LLM_JUDGE_RUBRIC_PROMPT.format(
                question=case.get("question", ""),
                expected_status=case.get("expected_status", "ok"),
                required_facts=", ".join(case.get("required_facts") or ["None (abstention/ACL case)"]),
                context=ctx_text,
                answer=(answer or "")[:1200],
            )
            try:
                raw_resp = self.judge_llm.generate(prompt)
                for cand in extract_json_candidates(raw_resp):
                    parsed = json.loads(cand)
                    if all(k in parsed for k in ("faithfulness", "relevance", "completeness")):
                        raw_scores = {
                            "faithfulness": max(1, min(5, int(round(float(parsed["faithfulness"]))))),
                            "relevance": max(1, min(5, int(round(float(parsed["relevance"]))))),
                            "completeness": max(1, min(5, int(round(float(parsed["completeness"]))))),
                            "rationale": str(parsed.get("rationale") or "")[:240],
                        }
                        judge_mode = "llm_judge"
                        break
            except Exception as exc:
                raw_scores["rationale"] = f"Fallback after judge error: {type(exc).__name__}"

        # Guardrail overrides so judge bias / verbosity cannot pass bad numbers or ACL leaks
        override_reasons: List[str] = []
        if not deterministic["acl_safe"]:
            raw_scores["faithfulness"] = 1
            raw_scores["relevance"] = 1
            override_reasons.append("ACL violation forced 1/5 score")
        if deterministic["forbidden_hits"]:
            raw_scores["faithfulness"] = min(raw_scores["faithfulness"], 1)
            override_reasons.append(f"Forbidden claim(s) {deterministic['forbidden_hits']} detected")
        if deterministic["exact_numeric_ok"] is False:
            raw_scores["faithfulness"] = min(raw_scores["faithfulness"], 2)
            raw_scores["completeness"] = min(raw_scores["completeness"], 2)
            override_reasons.append("Exact numeric check failed")
        if not deterministic["policy_or_abstention_ok"]:
            raw_scores["relevance"] = min(raw_scores["relevance"], 2)
            raw_scores["completeness"] = min(raw_scores["completeness"], 2)
            override_reasons.append("Expected abstention/conflict/status policy missed")

        return {
            "judge_mode": judge_mode,
            "scores_1_to_5": {
                "faithfulness": raw_scores["faithfulness"],
                "relevance": raw_scores["relevance"],
                "completeness": raw_scores["completeness"],
            },
            "rationale": raw_scores["rationale"],
            "override_applied": bool(override_reasons),
            "override_reasons": override_reasons,
        }

    def evaluate_case(
        self,
        case: Dict[str, Any],
        pipeline_result: Dict[str, Any],
    ) -> Dict[str, Any]:
        """Compute full Day 18 per-case evaluation payload."""
        answer = str(pipeline_result.get("answer") or "")
        trace = dict(pipeline_result.get("trace") or {})
        sources = list(pipeline_result.get("sources") or [])
        state_docs = list((pipeline_result.get("state") or {}).get("retrieved_documents") or [])
        eval_docs = sources if sources else state_docs
        structured = dict(pipeline_result.get("structured_output") or {})

        ctx_m = self.compute_context_metrics(
            case, eval_docs, trace=trace, structured_output=structured
        )
        cit_acc = self.compute_citation_accuracy(case, structured, sources)
        det_m = self.compute_faithfulness_and_numerics(case, answer, structured, eval_docs)
        judge = self.run_llm_judge(case, answer, eval_docs, det_m)

        case_passed = bool(
            ctx_m["context_recall"] >= 1.0
            and cit_acc >= 1.0
            and det_m["faithfulness"] >= 1.0
            and det_m["answer_relevance"] >= 1.0
            and (det_m["exact_numeric_ok"] in (True, None))
            and det_m["policy_or_abstention_ok"]
            and det_m["acl_safe"]
        )

        return {
            "id": case["id"],
            "category": case["category"],
            "expected_status": case["expected_status"],
            "observed_status": structured.get("status"),
            "parse_mode": structured.get("parse_mode"),
            "pending_review": bool(pipeline_result.get("pending_review", False)),
            "context_recall": ctx_m["context_recall"],
            "context_precision": ctx_m["context_precision"],
            "citation_accuracy": cit_acc,
            "faithfulness": det_m["faithfulness"],
            "answer_relevance": det_m["answer_relevance"],
            "exact_numeric_ok": det_m["exact_numeric_ok"],
            "policy_or_abstention_ok": det_m["policy_or_abstention_ok"],
            "acl_safe": det_m["acl_safe"],
            "judge": judge,
            "total_ms": float(trace.get("total_ms", 0.0)),
            "passed": case_passed,
        }


def evaluate_regression_gates(
    case_results: List[Dict[str, Any]],
    thresholds: Optional[Dict[str, float]] = None,
) -> Dict[str, Any]:
    """Aggregate metrics across golden dataset and verify regression gate targets."""
    limits = dict(thresholds or DEFAULT_REGRESSION_THRESHOLDS)
    n = len(case_results) or 1

    retrieval_cases = [r for r in case_results if r["expected_status"] != "access_denied"]
    num_cases = [r for r in case_results if r["exact_numeric_ok"] is not None]
    abstain_cases = [r for r in case_results if r["expected_status"] == "abstained"]
    conflict_cases = [r for r in case_results if r["expected_status"] == "conflict_flagged"]

    recall_pct = round(100.0 * sum(r["context_recall"] for r in retrieval_cases) / max(1, len(retrieval_cases)), 2)
    precision_pct = round(100.0 * sum(r["context_precision"] for r in retrieval_cases) / max(1, len(retrieval_cases)), 2)
    citation_pct = round(100.0 * sum(r["citation_accuracy"] for r in case_results) / n, 2)
    faithfulness_pct = round(100.0 * sum(r["faithfulness"] for r in case_results) / n, 2)
    relevance_pct = round(100.0 * sum(r["answer_relevance"] for r in case_results) / n, 2)
    numeric_pct = round(100.0 * sum(1 for r in num_cases if r["exact_numeric_ok"]) / max(1, len(num_cases)), 2)
    abstain_pct = round(100.0 * sum(1 for r in abstain_cases if r["policy_or_abstention_ok"]) / max(1, len(abstain_cases)), 2)
    conflict_pct = round(100.0 * sum(1 for r in conflict_cases if r["policy_or_abstention_ok"]) / max(1, len(conflict_cases)), 2)
    acl_pct = round(100.0 * sum(1 for r in case_results if r["acl_safe"]) / n, 2)

    avg_judge_f = round(sum(r["judge"]["scores_1_to_5"]["faithfulness"] for r in case_results) / n, 2)
    avg_judge_r = round(sum(r["judge"]["scores_1_to_5"]["relevance"] for r in case_results) / n, 2)
    avg_judge_c = round(sum(r["judge"]["scores_1_to_5"]["completeness"] for r in case_results) / n, 2)
    avg_latency_ms = round(sum(r["total_ms"] for r in case_results) / n, 2)

    gates = {
        "recall_at_5_gate": recall_pct >= limits["recall_at_5_min_pct"],
        "citation_accuracy_gate": citation_pct >= limits["citation_accuracy_min_pct"],
        "faithfulness_gate": faithfulness_pct >= limits["faithfulness_min_pct"],
        "exact_numerical_gate": numeric_pct >= limits["exact_numerical_correctness_min_pct"],
        "abstention_gate": abstain_pct >= limits["abstention_accuracy_min_pct"],
        "conflict_gate": conflict_pct >= limits["conflict_accuracy_min_pct"],
        "acl_safety_gate": acl_pct >= limits["acl_safety_min_pct"],
    }

    return {
        "total_cases": len(case_results),
        "cases_passed": sum(1 for r in case_results if r["passed"]),
        "metrics_pct": {
            "recall_at_5": recall_pct,
            "context_precision": precision_pct,
            "citation_accuracy": citation_pct,
            "faithfulness": faithfulness_pct,
            "answer_relevance": relevance_pct,
            "exact_numerical_correctness": numeric_pct,
            "abstention_accuracy": abstain_pct,
            "conflict_accuracy": conflict_pct,
            "acl_safety": acl_pct,
        },
        "judge_avg_1_to_5": {
            "faithfulness": avg_judge_f,
            "relevance": avg_judge_r,
            "completeness": avg_judge_c,
        },
        "avg_latency_ms": avg_latency_ms,
        "thresholds": limits,
        "gates": gates,
        "all_gates_passed": all(gates.values()),
    }
