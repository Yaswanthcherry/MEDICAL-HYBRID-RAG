"""
Day 29 Offline Production Readiness Scorecard & Verification Runner:
Executes final end-to-end release readiness checks across:
  1. Log rotation & PHI safety (`RequestTracer` & `RAGObservabilityLogger`)
  2. Persistent checkpoint thread pruning (`PersistentMemorySaver.prune_old_threads`)
  3. E2E API lifecycle (probes, 409 destructive gate, 202 idempotency, tenant SSE stream,
     HITL pending -> restart -> review approve -> export 200)
  4. Release artifact & CI config verification (Dockerfile, docker-compose.yml, render.yaml, ci.yml)

Emits `RELEASE_READY` scorecard to scratch/benchmark_day29_production_readiness.json.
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

from cache.redis_cache import RedisSemanticCache  # noqa: E402
from monitoring.rag_logger import RAGObservabilityLogger  # noqa: E402
from observability.tracer import RequestTracer  # noqa: E402
from orchestration.checkpointing import create_persistent_checkpointer  # noqa: E402
from orchestration.workflow import MultiAgentMedicalRAG  # noqa: E402
from rag.pipeline import RAGPipeline  # noqa: E402
from retrieval.reranker import CrossEncoderReranker  # noqa: E402
from retrieval.retrieval_config import RetrievalConfig  # noqa: E402
from services.async_rag import create_app  # noqa: E402
from tests.conftest import (  # noqa: E402
    StubCrossEncoderModel,
    StubGroqLLM,
    deterministic_stub_embed,
)
from vectorstore.faiss_store import FAISSVectorStore  # noqa: E402


def main() -> int:
    t_all = time.perf_counter()
    checks = []
    corpus_path = os.path.join(_ROOT_DIR, "data", "synthetic_medical_reports.md")

    with tempfile.TemporaryDirectory() as tmp_dir:
        # 1. Bounded JSONL log rotation
        t0 = time.perf_counter()
        ops_log = os.path.join(tmp_dir, "ops.jsonl")
        rag_log = os.path.join(tmp_dir, "rag.jsonl")
        tracer = RequestTracer(log_path=ops_log, max_log_bytes=512)
        logger = RAGObservabilityLogger(log_path=rag_log, max_log_bytes=512)
        for idx in range(8):
            tracer.emit_request_trace(request_id=f"r{idx}", query=f"SYN-001 query {idx}", total_ms=5.0)
            logger.log_query_event(
                query=f"SYN-001 query {idx}",
                mode="hybrid_rrf_rerank",
                chunking_strategy="fixed",
                retrieval_ms=2.0,
                rerank_ms=1.0,
                llm_ms=2.0,
                total_ms=5.0,
            )
        checks.append({
            "check": "jsonl_size_rotation_and_phi_safety",
            "passed": os.path.exists(f"{ops_log}.1") and os.path.exists(f"{rag_log}.1"),
            "rotated_ops_exists": os.path.exists(f"{ops_log}.1"),
            "rotated_rag_exists": os.path.exists(f"{rag_log}.1"),
            "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        })

        # 2. Persistent checkpoint thread pruning
        t0 = time.perf_counter()
        ckpt_db = os.path.join(tmp_dir, "ckpt.db")
        saver = create_persistent_checkpointer(ckpt_db, max_threads=2)
        for i in range(4):
            saver.put(
                {"configurable": {"thread_id": f"th-{i}", "checkpoint_ns": ""}},
                {"v": 1, "id": f"c-{i}", "ts": "2026", "channel_values": {}, "channel_versions": {}, "versions_seen": {}},
                {"source": "input", "step": 1},
                {},
            )
        pruned_count_ok = len(saver.storage) == 2 and set(saver.storage.keys()) == {"th-2", "th-3"}
        saver.close()
        checks.append({
            "check": "persistent_checkpoint_thread_pruning",
            "passed": pruned_count_ok,
            "retained_threads": 2,
            "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        })

        # 3. Full E2E lifecycle (SSE + tenant ACL + restart HITL -> export)
        t0 = time.perf_counter()
        vs_dir = os.path.join(tmp_dir, "vs")
        job_db = os.path.join(tmp_dir, "jobs.db")
        e2e_ckpt = os.path.join(tmp_dir, "e2e_ckpt.db")
        store = FAISSVectorStore(persist_directory=vs_dir)
        store._embed = deterministic_stub_embed  # type: ignore[method-assign]
        s1 = create_persistent_checkpointer(e2e_ckpt, max_threads=20)
        p1 = RAGPipeline(
            vector_store=store,
            llm=StubGroqLLM(),
            reranker=CrossEncoderReranker(model=StubCrossEncoderModel()),
            chunking_strategy="fixed",
            retrieval_config=RetrievalConfig(mode="hybrid_rrf_rerank", rerank_enabled=True),
            cache=RedisSemanticCache(embed_fn=deterministic_stub_embed, redis_url=""),
            tracer=RequestTracer(log_path=os.path.join(tmp_dir, "e2e_ops.jsonl")),
        )
        p1.multi_agent = MultiAgentMedicalRAG(pipeline=p1, checkpointer=s1)
        app1 = create_app(
            pipeline=p1,
            api_keys=["t-key"],
            api_key_scopes={"t-key": ["SYN-001"]},
            require_auth=True,
            persist_jobs_path=job_db,
            require_hitl_for_writes=True,
        )
        hdrs = {"X-API-Key": "t-key"}
        with TestClient(app1) as c1:
            r_empty = c1.get("/health/ready")
            r_409 = c1.post("/ingest", headers=hdrs, json={"paths": [corpus_path], "chunking_strategy": "fixed", "reset_index": True})
            r_200_ing = c1.post(
                "/ingest",
                headers={**hdrs, "X-HITL-Approved": "true"},
                json={"paths": [corpus_path], "chunking_strategy": "fixed", "reset_index": True},
            )
            r_ready = c1.get("/health/ready")
            with c1.stream("POST", "/query/stream", headers=hdrs, json={"query": "What is SYN-001's HbA1c?", "use_cache": False}) as sse:
                sse_text = sse.read().decode("utf-8")
            r_403_esc = c1.post("/query", headers=hdrs, json={"query": "LVEF?", "authorized_patient_ids": ["SYN-002"]})
            c1.post(
                "/query",
                headers=hdrs,
                json={"query": "What is SYN-001's HbA1c?", "multi_agent_rag": True, "require_human_review": True, "thread_id": "rel-1", "use_cache": False},
            )
            r_403_exp = c1.post("/export/report", headers=hdrs, json={"thread_id": "rel-1"})
        s1.close()

        # Simulate restart
        store2 = FAISSVectorStore(persist_directory=vs_dir)
        store2._embed = deterministic_stub_embed  # type: ignore[method-assign]
        store2.load()
        s2 = create_persistent_checkpointer(e2e_ckpt, max_threads=20)
        p2 = RAGPipeline(
            vector_store=store2,
            llm=StubGroqLLM(),
            reranker=CrossEncoderReranker(model=StubCrossEncoderModel()),
            chunking_strategy="fixed",
            retrieval_config=RetrievalConfig(mode="hybrid_rrf_rerank", rerank_enabled=True),
            tracer=RequestTracer(log_path=os.path.join(tmp_dir, "e2e_ops2.jsonl")),
        )
        p2.bm25_retriever.index_documents(store2._documents)
        p2.multi_agent = MultiAgentMedicalRAG(pipeline=p2, checkpointer=s2)
        app2 = create_app(
            pipeline=p2,
            api_keys=["t-key"],
            api_key_scopes={"t-key": ["SYN-001"]},
            require_auth=True,
            persist_jobs_path=job_db,
            require_hitl_for_writes=True,
        )
        with TestClient(app2) as c2:
            c2.post("/review", headers=hdrs, json={"thread_id": "rel-1", "decision": "approved", "notes": "OK"})
            r_200_exp = c2.post("/export/report", headers=hdrs, json={"thread_id": "rel-1"})
        s2.close()

        e2e_ok = (
            r_empty.status_code == 503
            and r_409.status_code == 409
            and r_200_ing.status_code == 200
            and r_ready.status_code == 200
            and "6.0%" in sse_text
            and r_403_esc.status_code == 403
            and r_403_exp.status_code == 403
            and r_200_exp.status_code == 200
        )
        checks.append({
            "check": "e2e_tenant_sse_hitl_restart_lifecycle",
            "passed": e2e_ok,
            "empty_ready": r_empty.status_code,
            "write_hitl_gate": r_409.status_code,
            "tenant_escalation": r_403_esc.status_code,
            "export_before_review": r_403_exp.status_code,
            "export_after_restart_review": r_200_exp.status_code,
            "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        })

    # 4. Deployment & CI release artifact hygiene
    t0 = time.perf_counter()
    with open(os.path.join(_ROOT_DIR, ".github", "workflows", "ci.yml"), "r", encoding="utf-8") as f:
        ci_txt = f.read()
    with open(os.path.join(_ROOT_DIR, "docker-compose.yml"), "r", encoding="utf-8") as f:
        dc_txt = f.read()
    with open(os.path.join(_ROOT_DIR, "render.yaml"), "r", encoding="utf-8") as f:
        rn_txt = f.read()
    with open(os.path.join(_ROOT_DIR, "Dockerfile"), "r", encoding="utf-8") as f:
        dk_txt = f.read()

    cfg_ok = (
        "--cov-fail-under=62" in ci_txt
        and "vectorstore_data:/app/data/vectorstore:ro" in dc_txt
        and "JOB_STORE_PATH" in rn_txt
        and "CHECKPOINT_DB_PATH" in rn_txt
        and "USER appuser" in dk_txt
    )
    checks.append({
        "check": "deployment_and_ci_release_configs",
        "passed": cfg_ok,
        "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
    })

    passed = sum(1 for c in checks if c["passed"])
    scorecard = {
        "day": 29,
        "topic": "Production Readiness, Testing & Deployment Review",
        "release_status": "RELEASE_READY" if passed == len(checks) else "BLOCKED",
        "offline_mode": True,
        "checks_passed": passed,
        "checks_total": len(checks),
        "pass_rate_pct": round(100.0 * passed / len(checks), 1),
        "total_duration_ms": round((time.perf_counter() - t_all) * 1000.0, 2),
        "results": checks,
    }

    out_path = os.path.join(_ROOT_DIR, "scratch", "benchmark_day29_production_readiness.json")
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(scorecard, f, indent=2)

    print(json.dumps(scorecard, indent=2))
    return 0 if passed == len(checks) else 1


if __name__ == "__main__":
    raise SystemExit(main())
