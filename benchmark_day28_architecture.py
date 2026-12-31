"""
Day 28 Offline Advanced AI Architecture & Production Engineering Benchmark:
Verifies offline:
  1. SQLite BackgroundIngestionQueue persistence, Idempotency-Key deduplication, & stale recovery
  2. PersistentMemorySaver HITL checkpoint survival across workflow restarts
  3. Atomic FAISSVectorStore persist()/load() + versioned manifest.json
  4. API_KEY_SCOPES tenant isolation (`403 TENANT_SCOPE_FORBIDDEN` on escalation)
  5. Fail-closed auth in `APP_ENV=production` (`401 AUTH_MISCONFIGURED` when keys unset)

Saves structured results to scratch/benchmark_day28_architecture.json.
"""
from __future__ import annotations

import json
import os
import sqlite3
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
from services.job_queue import BackgroundIngestionQueue  # noqa: E402
from tests.conftest import (  # noqa: E402
    StubCrossEncoderModel,
    StubGroqLLM,
    deterministic_stub_embed,
)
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
    t_all = time.perf_counter()
    results = []
    corpus_path = os.path.join(_ROOT_DIR, "data", "synthetic_medical_reports.md")

    with tempfile.TemporaryDirectory() as tmp_dir:
        pipeline = _build_offline_pipeline(tmp_dir)

        # 1. Persistent job queue, stale recovery, & idempotency dedup
        t0 = time.perf_counter()
        job_db = os.path.join(tmp_dir, "jobs.db")
        conn = sqlite3.connect(job_db)
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS ingest_jobs (
                job_id TEXT PRIMARY KEY, idempotency_key TEXT, status TEXT NOT NULL,
                chunking_strategy TEXT NOT NULL, reset_index INTEGER NOT NULL,
                paths_count INTEGER NOT NULL, created_at TEXT NOT NULL,
                started_at TEXT, completed_at TEXT, duration_ms REAL,
                result_json TEXT, error TEXT, worker_pid INTEGER, created_seq INTEGER
            )
            """
        )
        conn.execute(
            """
            INSERT INTO ingest_jobs (
                job_id, idempotency_key, status, chunking_strategy, reset_index,
                paths_count, created_at, worker_pid, created_seq
            ) VALUES ('job-crashed', NULL, 'running', 'fixed', 0, 1, '2026-12-30T00:00:00Z', 99999, 1)
            """
        )
        conn.commit()
        conn.close()

        app_jobs = create_app(pipeline=pipeline, persist_jobs_path=job_db, require_hitl_for_writes=False)
        with TestClient(app_jobs) as client:
            stale_resp = client.get("/jobs/job-crashed")
            j1 = client.post(
                "/ingest/async",
                headers={"X-Idempotency-Key": "bench-idem-28"},
                json={"paths": [corpus_path], "chunking_strategy": "fixed", "reset_index": False},
            )
            j2 = client.post(
                "/ingest/async",
                headers={"X-Idempotency-Key": "bench-idem-28"},
                json={"paths": [corpus_path], "chunking_strategy": "fixed", "reset_index": False},
            )
            job_id = j1.json()["job_id"]
        q_restarted = BackgroundIngestionQueue(persist_path=job_db)
        reloaded_job = q_restarted.get_job(job_id)
        q_restarted.close()
        results.append({
            "check": "persistent_job_store_idempotency_recovery",
            "passed": (
                stale_resp.json()["status"] == "failed"
                and j1.status_code == 202
                and j2.json()["job_id"] == job_id
                and j2.json()["deduplicated"] is True
                and reloaded_job is not None
            ),
            "stale_recovered_status": stale_resp.json()["status"],
            "deduplicated": j2.json()["deduplicated"],
            "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        })

        # 2. Persistent LangGraph HITL checkpoint survival across restarts
        t0 = time.perf_counter()
        ckpt_db = os.path.join(tmp_dir, "ckpt.db")
        s1 = create_persistent_checkpointer(ckpt_db)
        ma1 = MultiAgentMedicalRAG(pipeline=pipeline, checkpointer=s1)
        paused = ma1.run(
            question="What is SYN-001's HbA1c?",
            thread_id="bench-hitl-restart",
            authorized_patient_ids=["SYN-001"],
            require_human_review=True,
        )
        s1.close()

        s2 = create_persistent_checkpointer(ckpt_db)
        ma2 = MultiAgentMedicalRAG(pipeline=pipeline, checkpointer=s2)
        resumed = ma2.resume_review("bench-hitl-restart", decision="approved", reviewer="Clinician")
        s2.close()
        results.append({
            "check": "persistent_hitl_checkpoint_survival",
            "passed": (
                paused["approval_status"] == "pending"
                and resumed["approval_status"] == "approved"
                and "6.0%" in resumed["reviewed_summary"]
            ),
            "paused_status": paused["approval_status"],
            "resumed_status": resumed["approval_status"],
            "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        })

        # 3. Atomic FAISS persistence & versioned manifest
        t0 = time.perf_counter()
        vs_dir = os.path.join(tmp_dir, "atomic_vs")
        st1 = FAISSVectorStore(persist_directory=vs_dir)
        st1._embed = deterministic_stub_embed  # type: ignore[method-assign]
        st1.build_from_documents([{"chunk_id": "c1", "document_id": "SYN-001", "text": "HbA1c 6.0%"}])
        st1.persist()
        manifest = st1.get_manifest()
        st2 = FAISSVectorStore(persist_directory=vs_dir)
        loaded_ok = st2.load()
        results.append({
            "check": "atomic_faiss_persist_and_manifest",
            "passed": (
                manifest is not None
                and manifest.get("schema_version") == 28
                and loaded_ok is True
                and st2.document_count == 1
                and not any(f.endswith(".tmp") for f in os.listdir(vs_dir))
            ),
            "schema_version": (manifest or {}).get("schema_version"),
            "reloaded_docs": st2.document_count,
            "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        })

        # 4 & 5. Tenant API_KEY_SCOPES binding + fail-closed prod auth
        t0 = time.perf_counter()
        prev_env = os.environ.get("APP_ENV")
        os.environ["APP_ENV"] = "production"
        try:
            prod_app = create_app(pipeline=pipeline)
            with TestClient(prod_app) as prod_client:
                r_401 = prod_client.post("/query", json={"query": "What is SYN-001's HbA1c?"})
        finally:
            if prev_env is None:
                os.environ.pop("APP_ENV", None)
            else:
                os.environ["APP_ENV"] = prev_env

        scoped_app = create_app(
            pipeline=pipeline,
            api_keys=["tenant-key-1"],
            api_key_scopes={"tenant-key-1": ["SYN-001"]},
            require_auth=True,
        )
        with TestClient(scoped_app) as s_client:
            r_200 = s_client.post(
                "/query",
                headers={"X-API-Key": "tenant-key-1"},
                json={"query": "What is the HbA1c?", "use_cache": False},
            )
            r_403 = s_client.post(
                "/query",
                headers={"X-API-Key": "tenant-key-1"},
                json={
                    "query": "What is SYN-002's LVEF?",
                    "authorized_patient_ids": ["SYN-002"],
                    "use_cache": False,
                },
            )
        results.append({
            "check": "tenant_key_scope_and_prod_fail_closed",
            "passed": (
                r_401.status_code == 401
                and r_200.status_code == 200
                and r_403.status_code == 403
            ),
            "prod_unconfigured_status": r_401.status_code,
            "tenant_allowed_status": r_200.status_code,
            "tenant_escalation_status": r_403.status_code,
            "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        })

    passed = sum(1 for r in results if r["passed"])
    summary = {
        "day": 28,
        "topic": "Advanced AI Application Architecture & Production Engineering",
        "offline_mode": True,
        "checks_passed": passed,
        "checks_total": len(results),
        "pass_rate_pct": round(100.0 * passed / len(results), 1),
        "total_duration_ms": round((time.perf_counter() - t_all) * 1000.0, 2),
        "results": results,
    }

    out_path = os.path.join(_ROOT_DIR, "scratch", "benchmark_day28_architecture.json")
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print(json.dumps(summary, indent=2))
    return 0 if passed == len(results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
