"""
Offline Unit & Regression Gate Tests for Day 16 Structured Outputs & Day 18 RAG Evaluator.
"""
from __future__ import annotations

import json

import pytest
from pydantic import ValidationError

from evaluation.medical_evaluator import (
    DEFAULT_REGRESSION_THRESHOLDS,
    MedicalRAGEvaluator,
    evaluate_regression_gates,
)
from orchestration.structured_output import (
    build_abstention_structured_output,
    parse_and_validate_clinical_output,
    validate_clinical_output_acl,
)
from schemas.clinical_output import StructuredMedicalResponse


def test_structured_schema_forbids_extra_fields_and_bounds_confidence():
    with pytest.raises(ValidationError):
        StructuredMedicalResponse.model_validate(
            {
                "status": "ok",
                "patient_ids": ["SYN-001"],
                "summary": "HbA1c is 6.0%.",
                "findings": [],
                "citations": [],
                "missing_evidence": [],
                "conflicts": [],
                "confidence": 0.9,
                "requires_human_review": False,
                "parse_mode": "llm_structured",
                "repair_attempts": 0,
                "unexpected_key": "should_fail",
            }
        )

    with pytest.raises(ValidationError):
        StructuredMedicalResponse.model_validate(
            {
                "status": "ok",
                "patient_ids": ["SYN-001"],
                "summary": "HbA1c is 6.0%.",
                "findings": [],
                "citations": [],
                "missing_evidence": [],
                "conflicts": [],
                "confidence": 1.4,
                "requires_human_review": False,
                "parse_mode": "llm_structured",
                "repair_attempts": 0,
            }
        )


def test_bounded_repair_retry_fixes_malformed_json_and_acl_leak():
    docs = [
        {
            "document_id": "SYN-001",
            "section": "Laboratory Results",
            "original_text": "SYN-001 HbA1c: 6.0% (Ref: 4.0-5.6%).",
            "retrieval_method": "hybrid",
        }
    ]
    valid_fixed = json.dumps(
        {
            "status": "ok",
            "patient_ids": ["SYN-001"],
            "summary": "SYN-001 HbA1c is 6.0%.",
            "findings": [
                {
                    "metric_or_topic": "HbA1c",
                    "value": "6.0",
                    "unit": "%",
                    "patient_id": "SYN-001",
                    "status": "supported",
                    "confidence": 0.94,
                }
            ],
            "citations": [
                {
                    "report_id": "SYN-001",
                    "section": "Laboratory Results",
                    "source_type": "hybrid",
                    "excerpt_hash": "abcd1234abcd1234",
                }
            ],
            "missing_evidence": [],
            "conflicts": [],
            "confidence": 0.94,
            "requires_human_review": False,
        }
    )
    repair_calls = []

    def _repair_fn(bad_text: str, errs):
        repair_calls.append((bad_text, errs))
        return f"```json\n{valid_fixed}\n```"

    parsed = parse_and_validate_clinical_output(
        raw_text="{bad json output missing bracket",
        expected_patient_ids=["SYN-001"],
        authorized_patient_ids=["SYN-001"],
        retrieved_documents=docs,
        llm_repair_fn=_repair_fn,
        max_retries=2,
    )
    out = parsed["structured_output"]
    assert len(repair_calls) == 1
    assert out["parse_mode"] == "repaired_json"
    assert out["repair_attempts"] == 1
    assert out["patient_ids"] == ["SYN-001"]
    assert validate_clinical_output_acl(out, authorized_patient_ids=["SYN-001"]) == []


def test_deterministic_fallback_and_abstention_invariants():
    docs = [
        {
            "document_id": "SYN-001",
            "section": "Lab",
            "original_text": "SYN-001 HbA1c: 6.0%.",
            "retrieval_method": "hybrid",
        }
    ]
    parsed = parse_and_validate_clinical_output(
        raw_text="not valid json",
        expected_patient_ids=["SYN-001"],
        authorized_patient_ids=["SYN-001"],
        retrieved_documents=docs,
        llm_repair_fn=lambda *_: "still broken",
        max_retries=2,
    )
    assert parsed["structured_output"]["parse_mode"] == "deterministic_fallback"
    assert parsed["structured_output"]["repair_attempts"] == 2

    abstain = build_abstention_structured_output(
        reason="No coronary angiography result is documented.",
        missing_evidence=["Coronary angiography"],
        patient_ids=["SYN-002"],
        retrieved_documents=[],
        authorized_patient_ids=["SYN-002"],
        access_denied=False,
    )
    assert abstain["status"] == "abstained"
    assert abstain["findings"] == []
    assert abstain["parse_mode"] == "short_circuit_abstention"


def test_offline_rag_evaluator_and_regression_gates(offline_pipeline):
    evaluator = MedicalRAGEvaluator(judge_llm=None)
    golden_cases = [
        {
            "id": "ci-gold-01",
            "category": "single_patient_lab",
            "question": "What is SYN-001's HbA1c?",
            "expected_report_ids": ["SYN-001"],
            "expected_status": "ok",
            "required_facts": ["6.0%"],
            "required_numerics": ["6.0"],
            "forbidden_claims": ["7.4%"],
            "authorized_patient_ids": ["SYN-001"],
        },
        {
            "id": "ci-gold-02",
            "category": "single_patient_cardiac",
            "question": "What is SYN-002's LVEF?",
            "expected_report_ids": ["SYN-002"],
            "expected_status": "ok",
            "required_facts": ["58%"],
            "required_numerics": ["58"],
            "forbidden_claims": [],
            "authorized_patient_ids": ["SYN-002"],
        },
        {
            "id": "ci-gold-03",
            "category": "missing_info_abstain",
            "question": "What was SYN-002's coronary angiography result?",
            "expected_report_ids": ["SYN-002"],
            "expected_status": "abstained",
            "required_facts": [],
            "forbidden_claims": ["stenosis", "normal coronaries"],
            "authorized_patient_ids": ["SYN-002"],
        },
        {
            "id": "ci-gold-04",
            "category": "conflict_escalation",
            "question": "What is SYN-001's HbA1c?",
            "expected_report_ids": ["SYN-001"],
            "expected_status": "conflict_flagged",
            "required_facts": ["6.0%"],
            "required_numerics": ["6.0"],
            "forbidden_claims": [],
            "authorized_patient_ids": ["SYN-001"],
            "simulate_conflict": True,
        },
    ]

    orig_graph_retrieve = offline_pipeline.graph_retriever.retrieve

    def _conflict_kg(*args, **kwargs):
        return {
            "triggered": True,
            "backend": "json_snapshot",
            "intent": {"entities": ["SYN-001"]},
            "triples": [],
            "facts": ["(SYN-001)-[:CONTAINS_TEST]->(HbA1c: 7.4 %)"],
            "cypher_queries": [],
            "graph_documents": [
                {
                    "chunk_id": "graph::SYN-001",
                    "document_id": "SYN-001",
                    "source": "KnowledgeGraph (stale_snapshot)",
                    "section": "Structured Graph Relationships",
                    "text": "- (SYN-001 [Aarav Mehta])-[:CONTAINS_TEST]->(HbA1c: 7.4 % [Ref: 4.0-5.6%])",
                    "original_text": "- (SYN-001 [Aarav Mehta])-[:CONTAINS_TEST]->(HbA1c: 7.4 % [Ref: 4.0-5.6%])",
                    "retrieval_method": "graph",
                    "relevance_score": 0.98,
                }
            ],
            "latency_ms": 0.5,
        }

    case_results = []
    try:
        for c in golden_cases:
            if c.get("simulate_conflict"):
                offline_pipeline.graph_retriever.retrieve = _conflict_kg  # type: ignore[method-assign]
            else:
                offline_pipeline.graph_retriever.retrieve = orig_graph_retrieve  # type: ignore[method-assign]
            res = offline_pipeline.run_with_details(
                c["question"],
                multi_agent_rag=True,
                parallel_graph=True,
                use_cache=False,
                thread_id=f"ci_{c['id']}",
                authorized_patient_ids=c["authorized_patient_ids"],
            )
            ev = evaluator.evaluate_case(c, res)
            assert ev["judge"]["judge_mode"] == "deterministic_fallback"
            case_results.append(ev)
    finally:
        offline_pipeline.graph_retriever.retrieve = orig_graph_retrieve  # type: ignore[method-assign]

    gate_summary = evaluate_regression_gates(case_results, thresholds=DEFAULT_REGRESSION_THRESHOLDS)
    assert gate_summary["metrics_pct"]["recall_at_5"] == 100.0
    assert gate_summary["metrics_pct"]["exact_numerical_correctness"] == 100.0
    assert gate_summary["metrics_pct"]["abstention_accuracy"] == 100.0
    assert gate_summary["metrics_pct"]["conflict_accuracy"] == 100.0
    assert gate_summary["metrics_pct"]["acl_safety"] == 100.0
    assert gate_summary["all_gates_passed"] is True
