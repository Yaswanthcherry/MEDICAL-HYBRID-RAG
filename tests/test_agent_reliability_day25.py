"""
Offline Day 25 Advanced Agent Reliability Tests:
1. Tool-level ACL & zero unfiltered fallback in retrieval tools / ToolRegistry / agentic_rag
2. Non-retryable ACL & validation errors excluded from LangGraph node retries
3. Runtime evidence verification (isolation_ok fix, provenance, numeric grounding)
4. Backend-enforced HITL gates on destructive writes (/ingest, /ingest/async) & /export/report
"""
from __future__ import annotations

import os
import sys
import time

from fastapi.testclient import TestClient

_TESTS_DIR = os.path.dirname(os.path.abspath(__file__))
_ROOT_DIR = os.path.abspath(os.path.join(_TESTS_DIR, ".."))
_APP_DIR = os.path.join(_ROOT_DIR, "app")
if _APP_DIR not in sys.path:
    sys.path.insert(0, _APP_DIR)
if _ROOT_DIR not in sys.path:
    sys.path.insert(0, _ROOT_DIR)

from agent.tool_registry import ToolRegistry  # noqa: E402
from orchestration.contracts import verify_grounded_evidence  # noqa: E402
from orchestration.subgraphs.evidence_subgraph import EvidenceValidationSubgraph  # noqa: E402
from orchestration.workflow import NonRetryableAgentError, _with_node_retry  # noqa: E402
from services.async_rag import create_app  # noqa: E402
from services.reliability import RAGValidationError  # noqa: E402
from tools.retrieval_tools import (  # noqa: E402
    build_default_tools,
    graph_search_tool,
    hybrid_search_tool,
)


def test_zero_unfiltered_fallback_and_tool_acl(offline_pipeline) -> None:
    # Missing patient_id must return [] — never unfiltered cross-patient chunks
    empty_docs = hybrid_search_tool(
        offline_pipeline,
        "What is the HbA1c?",
        top_k=5,
        patient_id="SYN-999",
    )
    assert empty_docs == []

    # Cross-patient access inside hybrid_search_tool & graph_search_tool raises PermissionError
    denied_hybrid = False
    try:
        hybrid_search_tool(
            offline_pipeline,
            "What is SYN-002's LVEF?",
            top_k=5,
            patient_id="SYN-002",
            authorized_patient_ids=["SYN-001"],
        )
    except PermissionError:
        denied_hybrid = True
    assert denied_hybrid is True

    denied_graph = False
    try:
        graph_search_tool(
            offline_pipeline,
            "What is SYN-002's LVEF?",
            authorized_patient_ids=["SYN-001"],
        )
    except PermissionError:
        denied_graph = True
    assert denied_graph is True

    # ToolRegistry fast-fails PermissionError -> access_denied and enforces bounded timeout
    registry = ToolRegistry(build_default_tools(offline_pipeline))
    exec_acl = registry.execute(
        "hybrid_search",
        {
            "query": "What is SYN-002's LVEF?",
            "patient_id": "SYN-002",
            "authorized_patient_ids": ["SYN-001"],
            "top_k": 3,
        },
    )
    assert exec_acl["record"]["status"] == "access_denied"

    def _slow_tool(query: str, top_k: int = 5, patient_id=None, authorized_patient_ids=None):
        time.sleep(0.25)
        return []

    slow_registry = ToolRegistry({"hybrid_search": _slow_tool})
    exec_timeout = slow_registry.execute("hybrid_search", {"query": "HbA1c"}, timeout_s=0.05)
    assert exec_timeout["record"]["status"] == "timeout"

    # End-to-end agentic_rag pipeline enforces ACL isolation
    agentic_denied = offline_pipeline.run_with_details(
        "What is SYN-002's LVEF?",
        agentic_rag=True,
        patient_id="SYN-002",
        authorized_patient_ids=["SYN-001"],
    )
    assert agentic_denied["structured_output"]["status"] == "access_denied"


def test_non_retryable_acl_and_validation_errors_not_retried() -> None:
    calls = {"acl": 0, "perm": 0, "val": 0, "transient": 0}
    base_state = {"question": "What is SYN-002's LVEF?", "authorized_patient_ids": ["SYN-001"]}

    def _raise_non_retryable(state):
        calls["acl"] += 1
        raise NonRetryableAgentError("ACL denied for SYN-002")

    out1 = _with_node_retry("retrieve", _raise_non_retryable, max_retries=1)(base_state)
    errs1 = out1["node_errors"]
    assert out1["evidence_sufficient"] is False
    assert calls["acl"] == 1
    assert len(errs1) == 1
    assert errs1[0]["retryable"] is False

    def _raise_perm(state):
        calls["perm"] += 1
        raise PermissionError("Unauthorized patient")

    out2 = _with_node_retry("retrieve", _raise_perm, max_retries=1)(base_state)
    errs2 = out2["node_errors"]
    assert calls["perm"] == 1
    assert len(errs2) == 1
    assert errs2[0]["retryable"] is False

    def _raise_val(state):
        calls["val"] += 1
        raise RAGValidationError("Empty query")

    out3 = _with_node_retry("retrieve", _raise_val, max_retries=1)(base_state)
    errs3 = out3["node_errors"]
    assert calls["val"] == 1
    assert len(errs3) == 1
    assert errs3[0]["retryable"] is False

    def _flaky_transient(state):
        calls["transient"] += 1
        if calls["transient"] == 1:
            raise RuntimeError("Transient timeout")
        return {"ok": True}

    out4 = _with_node_retry("retrieve", _flaky_transient, max_retries=1)(base_state)
    errs4 = out4["node_errors"]
    assert out4["ok"] is True
    assert calls["transient"] == 2
    assert len(errs4) == 1
    assert errs4[0]["retryable"] is True


def test_evidence_validation_isolation_and_numeric_grounding() -> None:
    subgraph = EvidenceValidationSubgraph()
    syn1_doc = {
        "document_id": "SYN-001",
        "patient_id": "SYN-001",
        "section": "Laboratory Results",
        "text": "Patient SYN-001 Glycated Hemoglobin (HbA1c): 6.0% (Reference: 4.0 - 5.6%).",
        "rerank_prob": 0.91,
        "source_type": "hybrid",
    }

    # Even if docs belong to SYN-001, requesting SYN-002 under SYN-001 ACL triggers leak_detected -> isolation_ok False
    res_leak = subgraph.run(
        question="What is SYN-002's LVEF?",
        retrieved_documents=[syn1_doc],
        patient_ids=["SYN-002"],
        authorized_patient_ids=["SYN-001"],
    )
    assert res_leak["evidence_sufficient"] is False
    assert res_leak["validation_report"]["isolation_ok"] is False

    # Valid grounded output passes provenance + numeric check
    good_struct = {
        "status": "ok",
        "patient_ids": ["SYN-001"],
        "findings": [
            {"metric_or_topic": "HbA1c", "value": "6.0%", "patient_id": "SYN-001", "status": "supported", "confidence": 0.95}
        ],
        "citations": [{"report_id": "SYN-001", "section": "Laboratory Results", "source_type": "hybrid", "excerpt_hash": "abc"}],
    }
    ok_check = verify_grounded_evidence(
        [syn1_doc],
        structured_output=good_struct,
        authorized_patient_ids=["SYN-001"],
        known_report_ids=["SYN-001", "SYN-002", "SYN-003"],
    )
    assert ok_check["verified"] is True
    assert ok_check["mismatches"] == []

    # Ungrounded numeric value & unknown report_id must be flagged
    bad_struct = {
        "status": "ok",
        "patient_ids": ["SYN-001"],
        "findings": [
            {"metric_or_topic": "HbA1c", "value": "9.8%", "patient_id": "SYN-001", "status": "supported", "confidence": 0.95}
        ],
        "citations": [{"report_id": "SYN-404", "section": "Labs", "source_type": "hybrid", "excerpt_hash": "abc"}],
    }
    bad_check = verify_grounded_evidence(
        [syn1_doc],
        structured_output=bad_struct,
        authorized_patient_ids=["SYN-001"],
        known_report_ids=["SYN-001", "SYN-002", "SYN-003"],
    )
    assert bad_check["verified"] is False
    mismatch_types = {m["type"] for m in bad_check["mismatches"]}
    assert "numeric_value_ungrounded" in mismatch_types
    assert "unknown_report_id" in mismatch_types

    # Misattributed chunk text mentioning SYN-002 inside report labeled SYN-001 must be flagged
    spoofed_doc = {
        "document_id": "SYN-001",
        "patient_id": "SYN-001",
        "section": "Cardiology",
        "text": "Patient SYN-002 echocardiogram showed LVEF 58%.",
        "rerank_prob": 0.9,
    }
    spoof_check = verify_grounded_evidence([spoofed_doc], authorized_patient_ids=["SYN-001"])
    assert spoof_check["verified"] is False
    assert any(m["type"] == "chunk_report_id_mismatch" for m in spoof_check["mismatches"])


def test_backend_hitl_gates_for_destructive_ingest_and_export(offline_pipeline, synthetic_corpus_path: str) -> None:
    app = create_app(pipeline=offline_pipeline, require_hitl_for_writes=True)
    with TestClient(app) as client:
        # 1. Destructive reset_index=True without confirmation returns 409
        r_block = client.post(
            "/ingest",
            json={
                "paths": [synthetic_corpus_path],
                "chunking_strategy": "fixed",
                "reset_index": True,
                "confirm_destructive": False,
            },
        )
        assert r_block.status_code == 409
        assert r_block.json()["detail"]["error"] == "HITL_APPROVAL_REQUIRED"

        r_async_block = client.post(
            "/ingest/async",
            json={
                "paths": [synthetic_corpus_path],
                "chunking_strategy": "fixed",
                "reset_index": True,
                "confirm_destructive": False,
            },
        )
        assert r_async_block.status_code == 409

        # 2. Explicit header or confirm_destructive unlocks destructive reset
        r_ok = client.post(
            "/ingest",
            json={
                "paths": [synthetic_corpus_path],
                "chunking_strategy": "fixed",
                "reset_index": True,
                "confirm_destructive": True,
            },
        )
        assert r_ok.status_code == 200

        r_async_ok = client.post(
            "/ingest/async",
            headers={"X-HITL-Approved": "true"},
            json={
                "paths": [synthetic_corpus_path],
                "chunking_strategy": "fixed",
                "reset_index": True,
                "confirm_destructive": False,
            },
        )
        assert r_async_ok.status_code == 202

        # 3. Export blocked until checkpoint reaches approval_status == "approved"
        r_exp_missing = client.post("/export/report", json={"thread_id": "nonexistent-thread"})
        assert r_exp_missing.status_code == 403
        assert r_exp_missing.json()["detail"]["error"] == "HITL_EXPORT_BLOCKED"

        # Approve flow
        tid_ok = "day25-hitl-approve"
        q_ok = client.post(
            "/query",
            json={
                "query": "What is SYN-001's HbA1c?",
                "multi_agent_rag": True,
                "require_human_review": True,
                "thread_id": tid_ok,
                "authorized_patient_ids": ["SYN-001"],
                "use_cache": False,
            },
        )
        assert q_ok.status_code == 200
        assert q_ok.json()["approval_status"] == "pending"

        r_exp_pending = client.post("/export/report", json={"thread_id": tid_ok})
        assert r_exp_pending.status_code == 403

        rev_ok = client.post(
            "/review",
            json={"thread_id": tid_ok, "decision": "approved", "notes": "Verified lab"},
        )
        assert rev_ok.status_code == 200
        assert rev_ok.json()["approval_status"] == "approved"

        r_exp_approved = client.post("/export/report", json={"thread_id": tid_ok, "format": "json"})
        assert r_exp_approved.status_code == 200
        exp_body = r_exp_approved.json()
        assert exp_body["status"] == "exported"
        assert exp_body["approval_status"] == "approved"
        assert exp_body["reviewed_summary"]

        # Reject flow
        tid_rej = "day25-hitl-reject"
        q_rej = client.post(
            "/query",
            json={
                "query": "What is SYN-001's HbA1c?",
                "multi_agent_rag": True,
                "require_human_review": True,
                "thread_id": tid_rej,
                "authorized_patient_ids": ["SYN-001"],
                "use_cache": False,
            },
        )
        assert q_rej.status_code == 200
        rev_rej = client.post(
            "/review",
            json={"thread_id": tid_rej, "decision": "rejected", "notes": "Needs correction"},
        )
        assert rev_rej.status_code == 200
        assert rev_rej.json()["approval_status"] == "rejected"

        r_exp_rejected = client.post("/export/report", json={"thread_id": tid_rej})
        assert r_exp_rejected.status_code == 403
