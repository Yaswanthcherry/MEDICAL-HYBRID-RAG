"""
Day 25 Offline Reliability Benchmark:
Verifies zero unfiltered fallbacks, tool-level ACL + bounded timeouts, non-retryable ACL
errors inside LangGraph node retries, runtime evidence grounding & isolation_ok checks,
and backend-enforced HITL gates on /ingest and /export/report.

Outputs structured results to scratch/benchmark_day25_reliability.json.
"""
from __future__ import annotations

import json
import os
import sys
import tempfile
import time

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("TQDM_DISABLE", "1")

_ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
_APP_DIR = os.path.join(_ROOT_DIR, "app")
if _APP_DIR not in sys.path:
    sys.path.insert(0, _APP_DIR)
if _ROOT_DIR not in sys.path:
    sys.path.insert(0, _ROOT_DIR)

from fastapi.testclient import TestClient  # noqa: E402

from agent.tool_registry import ToolRegistry  # noqa: E402
from cache.redis_cache import RedisSemanticCache  # noqa: E402
from monitoring.rag_logger import RAGObservabilityLogger  # noqa: E402
from observability.tracer import RequestTracer  # noqa: E402
from orchestration.contracts import verify_grounded_evidence  # noqa: E402
from orchestration.subgraphs.evidence_subgraph import EvidenceValidationSubgraph  # noqa: E402
from orchestration.workflow import NonRetryableAgentError, _with_node_retry  # noqa: E402
from rag.pipeline import RAGPipeline  # noqa: E402
from retrieval.reranker import CrossEncoderReranker  # noqa: E402
from retrieval.retrieval_config import RetrievalConfig  # noqa: E402
from services.async_rag import create_app  # noqa: E402
from services.reliability import RAGValidationError  # noqa: E402
from tests.conftest import (  # noqa: E402
    StubCrossEncoderModel,
    StubGroqLLM,
    deterministic_stub_embed,
)
from tools.retrieval_tools import build_default_tools, hybrid_search_tool  # noqa: E402
from vectorstore.faiss_store import FAISSVectorStore  # noqa: E402


def _build_offline_pipeline(tmp_dir: str) -> RAGPipeline:
    store = FAISSVectorStore(persist_directory=os.path.join(tmp_dir, "faiss"))
    store._embed = deterministic_stub_embed  # type: ignore[method-assign]
    pipeline = RAGPipeline(
        vector_store=store,
        llm=StubGroqLLM(),
        reranker=CrossEncoderReranker(model=StubCrossEncoderModel()),
        chunking_strategy="fixed",
        retrieval_config=RetrievalConfig(
            mode="hybrid_rrf_rerank",
            dense_top_k=10,
            bm25_top_k=10,
            final_top_k=5,
            rerank_top_k=5,
            rrf_k=60,
            rerank_enabled=True,
        ),
        cache=RedisSemanticCache(embed_fn=deterministic_stub_embed, redis_url=""),
        logger=RAGObservabilityLogger(log_path=os.path.join(tmp_dir, "logs", "rag_events.jsonl")),
        tracer=RequestTracer(log_path=os.path.join(tmp_dir, "logs", "medical_llmops.jsonl")),
    )
    corpus_path = os.path.join(_ROOT_DIR, "data", "synthetic_medical_reports.md")
    pipeline.ingest(corpus_path, chunking_strategy="fixed", reset_index=True)
    return pipeline


def main() -> int:
    t_start = time.perf_counter()
    results = []

    with tempfile.TemporaryDirectory() as tmp_dir:
        pipeline = _build_offline_pipeline(tmp_dir)
        corpus_path = os.path.join(_ROOT_DIR, "data", "synthetic_medical_reports.md")

        # 1. Zero unfiltered fallback
        t0 = time.perf_counter()
        missing_docs = hybrid_search_tool(pipeline, "HbA1c", patient_id="SYN-999")
        empty_passed = missing_docs == []
        results.append({
            "check": "zero_unfiltered_fallback",
            "passed": empty_passed,
            "returned_chunks": len(missing_docs),
            "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        })

        # 2. Tool-level ACL + bounded timeout
        t0 = time.perf_counter()
        registry = ToolRegistry(build_default_tools(pipeline))
        acl_exec = registry.execute(
            "hybrid_search",
            {"query": "LVEF", "patient_id": "SYN-002", "authorized_patient_ids": ["SYN-001"], "top_k": 3},
        )
        slow_reg = ToolRegistry({
            "hybrid_search": lambda query, top_k=5, patient_id=None, authorized_patient_ids=None: (time.sleep(0.25), [])[1]
        })
        timeout_exec = slow_reg.execute("hybrid_search", {"query": "HbA1c"}, timeout_s=0.05)
        acl_passed = (
            acl_exec["record"]["status"] == "access_denied"
            and timeout_exec["record"]["status"] == "timeout"
        )
        results.append({
            "check": "tool_acl_and_timeout_guard",
            "passed": acl_passed,
            "acl_status": acl_exec["record"]["status"],
            "timeout_status": timeout_exec["record"]["status"],
            "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        })

        # 3. Non-retryable exclusion inside _with_node_retry
        t0 = time.perf_counter()
        attempts = {"acl": 0, "val": 0, "transient": 0}
        base_state = {"question": "What is SYN-002's LVEF?", "authorized_patient_ids": ["SYN-001"]}

        def _acl_err(state):
            attempts["acl"] += 1
            raise NonRetryableAgentError("ACL denied")

        def _val_err(state):
            attempts["val"] += 1
            raise RAGValidationError("Bad input")

        def _transient_err(state):
            attempts["transient"] += 1
            if attempts["transient"] == 1:
                raise RuntimeError("Transient hiccup")
            return {"recovered": "recovered"}

        out1 = _with_node_retry("retrieve", _acl_err, max_retries=1)(base_state)
        out2 = _with_node_retry("retrieve", _val_err, max_retries=1)(base_state)
        out3 = _with_node_retry("retrieve", _transient_err, max_retries=1)(base_state)
        e1 = out1["node_errors"]
        e2 = out2["node_errors"]
        retry_passed = (
            attempts["acl"] == 1
            and attempts["val"] == 1
            and attempts["transient"] == 2
            and e1[0]["retryable"] is False
            and e2[0]["retryable"] is False
            and out3.get("recovered") == "recovered"
        )
        results.append({
            "check": "non_retryable_acl_validation_skip",
            "passed": retry_passed,
            "acl_attempts": attempts["acl"],
            "validation_attempts": attempts["val"],
            "transient_attempts": attempts["transient"],
            "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        })

        # 4. Runtime evidence provenance, isolation_ok fix, and numeric grounding
        t0 = time.perf_counter()
        subgraph = EvidenceValidationSubgraph()
        syn1_doc = {
            "document_id": "SYN-001",
            "patient_id": "SYN-001",
            "section": "Laboratory Results",
            "text": "Patient SYN-001 Glycated Hemoglobin (HbA1c): 6.0% (Ref: 4.0-5.6%).",
            "rerank_prob": 0.92,
            "source_type": "hybrid",
        }
        leak_check = subgraph.run(
            question="What is SYN-002's LVEF?",
            retrieved_documents=[syn1_doc],
            patient_ids=["SYN-002"],
            authorized_patient_ids=["SYN-001"],
        )
        bad_num = verify_grounded_evidence(
            [syn1_doc],
            structured_output={
                "status": "ok",
                "patient_ids": ["SYN-001"],
                "findings": [{"metric_or_topic": "HbA1c", "value": "9.8%", "patient_id": "SYN-001"}],
                "citations": [{"report_id": "SYN-001", "section": "Laboratory Results"}],
            },
            authorized_patient_ids=["SYN-001"],
            known_report_ids=["SYN-001", "SYN-002", "SYN-003"],
        )
        good_num = verify_grounded_evidence(
            [syn1_doc],
            structured_output={
                "status": "ok",
                "patient_ids": ["SYN-001"],
                "findings": [{"metric_or_topic": "HbA1c", "value": "6.0%", "patient_id": "SYN-001"}],
                "citations": [{"report_id": "SYN-001", "section": "Laboratory Results"}],
            },
            authorized_patient_ids=["SYN-001"],
            known_report_ids=["SYN-001", "SYN-002", "SYN-003"],
        )
        grounding_passed = (
            leak_check["validation_report"]["isolation_ok"] is False
            and bad_num["verified"] is False
            and any(m["type"] == "numeric_value_ungrounded" for m in bad_num["mismatches"])
            and good_num["verified"] is True
        )
        results.append({
            "check": "evidence_isolation_and_numeric_grounding",
            "passed": grounding_passed,
            "isolation_ok_on_leak": leak_check["validation_report"]["isolation_ok"],
            "ungrounded_numeric_caught": any(m["type"] == "numeric_value_ungrounded" for m in bad_num["mismatches"]),
            "valid_evidence_verified": good_num["verified"],
            "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        })

        # 5. Backend HITL enforcement on /ingest and /export/report
        t0 = time.perf_counter()
        app = create_app(pipeline=pipeline, require_hitl_for_writes=True)
        with TestClient(app) as client:
            r_409 = client.post(
                "/ingest",
                json={
                    "paths": [corpus_path],
                    "chunking_strategy": "fixed",
                    "reset_index": True,
                    "confirm_destructive": False,
                },
            )
            r_200 = client.post(
                "/ingest",
                json={
                    "paths": [corpus_path],
                    "chunking_strategy": "fixed",
                    "reset_index": True,
                    "confirm_destructive": True,
                },
            )
            tid = "bench-day25-hitl"
            r_q = client.post(
                "/query",
                json={
                    "query": "What is SYN-001's HbA1c?",
                    "multi_agent_rag": True,
                    "require_human_review": True,
                    "thread_id": tid,
                    "authorized_patient_ids": ["SYN-001"],
                    "use_cache": False,
                },
            )
            r_403 = client.post("/export/report", json={"thread_id": tid})
            r_rev = client.post(
                "/review",
                json={"thread_id": tid, "decision": "approved", "notes": "Approved"},
            )
            r_exp = client.post("/export/report", json={"thread_id": tid})
        hitl_passed = (
            r_409.status_code == 409
            and r_200.status_code == 200
            and r_q.status_code == 200
            and r_rev.status_code == 200
            and r_403.status_code == 403
            and r_exp.status_code == 200
        )
        results.append({
            "check": "backend_hitl_writes_and_export_gate",
            "passed": hitl_passed,
            "unconfirmed_reset_status": r_409.status_code,
            "confirmed_reset_status": r_200.status_code,
            "unapproved_export_status": r_403.status_code,
            "approved_export_status": r_exp.status_code,
            "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        })

    passed_count = sum(1 for r in results if r["passed"])
    summary = {
        "day": 25,
        "topic": "Advanced Agent Reliability",
        "offline_mode": True,
        "checks_passed": passed_count,
        "checks_total": len(results),
        "pass_rate_pct": round((passed_count / len(results)) * 100.0, 1),
        "total_duration_ms": round((time.perf_counter() - t_start) * 1000.0, 2),
        "results": results,
    }

    out_path = os.path.join(_ROOT_DIR, "scratch", "benchmark_day25_reliability.json")
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print(json.dumps(summary, indent=2))
    return 0 if passed_count == len(results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
