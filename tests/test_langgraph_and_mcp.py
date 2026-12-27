"""
Offline Tests for Day 11–14 LangGraph Multi-Agent Orchestration, HITL & Day 15 MCP Server.
"""
from __future__ import annotations

from app.mcp.medical_mcp_server import (
    configure_runtime,
    get_report_details,
    get_report_test_results,
    search_medical_reports,
)
from orchestration.contracts import build_envelope


def test_langgraph_parallel_lookup_and_zero_llm_abstention(offline_pipeline, stub_llm):
    res = offline_pipeline.run_with_details(
        "What is SYN-001's HbA1c?",
        multi_agent_rag=True,
        parallel_graph=True,
        use_cache=False,
        thread_id="lg_syn001",
        authorized_patient_ids=["SYN-001"],
    )
    assert res["structured_output"]["status"] == "ok"
    assert "6.0%" in res["answer"]
    assert res["contract_violations"] == []
    assert len(res["agent_messages"]) >= 2

    # Missing clinical topic must abstain cleanly with zero additional LLM calls
    calls_before = len(stub_llm.calls)
    abst = offline_pipeline.run_with_details(
        "What was SYN-002's coronary angiography result?",
        multi_agent_rag=True,
        parallel_graph=True,
        use_cache=False,
        thread_id="lg_abstain",
        authorized_patient_ids=["SYN-002"],
    )
    assert len(stub_llm.calls) == calls_before
    assert abst["structured_output"]["status"] == "abstained"
    assert abst["structured_output"]["parse_mode"] == "short_circuit_abstention"
    assert abst["structured_output"]["findings"] == []


def test_langgraph_hitl_interrupt_approve_and_reject(offline_pipeline):
    paused = offline_pipeline.run_with_details(
        "What is SYN-002's LVEF?",
        multi_agent_rag=True,
        parallel_graph=True,
        use_cache=False,
        require_human_review=True,
        thread_id="hitl_approve_t1",
        authorized_patient_ids=["SYN-002"],
    )
    assert paused["pending_review"] is True
    assert paused["approval_status"] == "pending"
    assert paused["reviewed_summary"] == ""

    approved = offline_pipeline.resume_review(
        thread_id="hitl_approve_t1",
        decision="approved",
        reviewer="Dr. CI",
        notes="LVEF 58% verified.",
    )
    assert approved["approval_status"] == "approved"
    assert "58%" in approved["reviewed_summary"]

    paused_rej = offline_pipeline.run_with_details(
        "What is SYN-001's HbA1c?",
        multi_agent_rag=True,
        parallel_graph=True,
        use_cache=False,
        require_human_review=True,
        thread_id="hitl_reject_t2",
        authorized_patient_ids=["SYN-001"],
    )
    assert paused_rej["approval_status"] == "pending"
    rejected = offline_pipeline.resume_review(
        thread_id="hitl_reject_t2",
        decision="rejected",
        reviewer="Dr. CI",
        notes="Needs manual check.",
    )
    assert rejected["approval_status"] == "rejected"
    assert rejected["reviewed_summary"] == ""


def test_contract_envelope_rejects_invalid_confidence_and_acl_leak():
    env, violations = build_envelope(
        agent_name="TestAgent",
        task_id="bad_contract",
        status="ok",
        result={},
        evidence=[{"document_id": "SYN-002", "text": "LVEF 58%"}],
        errors=[],
        confidence=1.8,  # Invalid (>1.0)
        authorized_patient_ids=["SYN-001"],
    )
    assert env is None
    assert len(violations) >= 1


def test_mcp_server_tools_and_acl_boundaries(offline_pipeline):
    configure_runtime(pipeline=offline_pipeline)

    ok_res = search_medical_reports(
        query="What is SYN-001's HbA1c?",
        patient_id="SYN-001",
        authorized_patient_ids=["SYN-001"],
        top_k=3,
    )
    assert ok_res["status"] == "ok"
    assert ok_res["results_count"] >= 1
    assert all(r["document_id"] == "SYN-001" for r in ok_res["results"])

    abstain_res = search_medical_reports(
        query="What was SYN-002's coronary angiography result?",
        patient_id="SYN-002",
        authorized_patient_ids=["SYN-002"],
        top_k=3,
    )
    assert abstain_res["status"] == "abstained"
    assert abstain_res["results"] == []

    acl_denied = get_report_details("SYN-002", authorized_patient_ids=["SYN-001"])
    assert acl_denied["status"] == "access_denied"
    assert acl_denied["error_code"] == "UNAUTHORIZED_PATIENT_ACCESS"

    invalid_id = get_report_test_results("SYN-001'; DROP TABLE", authorized_patient_ids=["SYN-001"])
    assert invalid_id["status"] == "rejected"
    assert invalid_id["error_code"] == "INVALID_REPORT_ID"

    ok_tests = get_report_test_results("SYN-001", authorized_patient_ids=["SYN-001"])
    assert ok_tests["status"] == "ok"
    assert any("6.0" in str(t.get("value", "")) for t in ok_tests.get("test_results", []))
