"""
Offline Day 28 Advanced AI Architecture & Production Engineering Tests:
1. SQLite-backed BackgroundIngestionQueue persistence, Idempotency-Key deduplication,
   and stale queued/running job recovery across restarts
2. PersistentMemorySaver HITL checkpoint survival across MultiAgentMedicalRAG restarts
3. Atomic FAISSVectorStore persist()/load() with versioned manifest.json
4. Server-side API_KEY_SCOPES tenant binding (403 on escalation) + fail-closed prod auth
"""
from __future__ import annotations

import os
import sqlite3
import sys

from fastapi.testclient import TestClient

_TESTS_DIR = os.path.dirname(os.path.abspath(__file__))
_ROOT_DIR = os.path.abspath(os.path.join(_TESTS_DIR, ".."))
_APP_DIR = os.path.join(_ROOT_DIR, "app")
if _APP_DIR not in sys.path:
    sys.path.insert(0, _APP_DIR)
if _ROOT_DIR not in sys.path:
    sys.path.insert(0, _ROOT_DIR)

from orchestration.checkpointing import create_persistent_checkpointer  # noqa: E402
from orchestration.workflow import MultiAgentMedicalRAG  # noqa: E402
from services.async_rag import create_app  # noqa: E402
from services.job_queue import BackgroundIngestionQueue  # noqa: E402
from vectorstore.faiss_store import FAISSVectorStore  # noqa: E402
from tests.conftest import deterministic_stub_embed  # noqa: E402


def test_persistent_job_queue_idempotency_and_stale_recovery(
    tmp_path, offline_pipeline, synthetic_corpus_path: str
) -> None:
    db_path = str(tmp_path / "ingest_jobs.db")

    # Seed an orphaned 'running' job directly to simulate a previous process crash
    conn = sqlite3.connect(db_path)
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS ingest_jobs (
            job_id TEXT PRIMARY KEY,
            idempotency_key TEXT,
            status TEXT NOT NULL,
            chunking_strategy TEXT NOT NULL,
            reset_index INTEGER NOT NULL,
            paths_count INTEGER NOT NULL,
            created_at TEXT NOT NULL,
            started_at TEXT,
            completed_at TEXT,
            duration_ms REAL,
            result_json TEXT,
            error TEXT,
            worker_pid INTEGER,
            created_seq INTEGER
        )
        """
    )
    conn.execute(
        """
        INSERT INTO ingest_jobs (
            job_id, idempotency_key, status, chunking_strategy, reset_index,
            paths_count, created_at, worker_pid, created_seq
        ) VALUES ('job-orphan', NULL, 'running', 'fixed', 0, 1, '2026-12-30T00:00:00Z', 99999, 1)
        """
    )
    conn.commit()
    conn.close()

    # Boot app backed by persistent SQLite job store
    app = create_app(
        pipeline=offline_pipeline,
        persist_jobs_path=db_path,
        require_hitl_for_writes=False,
    )
    with TestClient(app) as client:
        assert app.state.rag_state["job_queue"].stale_recovered_count == 1
        stale = client.get("/jobs/job-orphan")
        assert stale.status_code == 200
        assert stale.json()["status"] == "failed"
        assert "restart" in stale.json()["error"].lower()

        # Idempotency-Key returns same job_id without launching duplicate task
        j1 = client.post(
            "/ingest/async",
            headers={"X-Idempotency-Key": "idem-day28-001"},
            json={"paths": [synthetic_corpus_path], "chunking_strategy": "fixed", "reset_index": False},
        )
        j2 = client.post(
            "/ingest/async",
            headers={"X-Idempotency-Key": "idem-day28-001"},
            json={"paths": [synthetic_corpus_path], "chunking_strategy": "fixed", "reset_index": False},
        )
        assert j1.status_code == 202
        assert j2.status_code == 202
        assert j2.json()["job_id"] == j1.json()["job_id"]
        assert j2.json()["deduplicated"] is True
        job_id = j1.json()["job_id"]

    # New queue instance reading same SQLite file retains completed job history
    q_restarted = BackgroundIngestionQueue(persist_path=db_path)
    try:
        persisted_job = q_restarted.get_job(job_id)
        assert persisted_job is not None
        assert persisted_job["idempotency_key"] == "idem-day28-001"
    finally:
        q_restarted.close()


def test_persistent_hitl_checkpoint_survives_restart(tmp_path, offline_pipeline) -> None:
    ckpt_db = str(tmp_path / "lg_ckpt.db")
    saver1 = create_persistent_checkpointer(ckpt_db)
    ma1 = MultiAgentMedicalRAG(pipeline=offline_pipeline, checkpointer=saver1)
    tid = "day28-restart-hitl"
    paused = ma1.run(
        question="What is SYN-001's HbA1c?",
        thread_id=tid,
        authorized_patient_ids=["SYN-001"],
        require_human_review=True,
    )
    assert paused["approval_status"] == "pending"
    assert paused["pending_review"] is True
    saver1.close()

    # Recreate checkpointer and workflow graph (simulating full worker restart)
    saver2 = create_persistent_checkpointer(ckpt_db)
    ma2 = MultiAgentMedicalRAG(pipeline=offline_pipeline, checkpointer=saver2)
    try:
        snap = ma2.get_checkpoint_state(tid)
        assert snap["has_checkpoint"] is True
        assert snap["approval_status"] == "pending"
        resumed = ma2.resume_review(tid, decision="approved", reviewer="Dr. Restart", notes="Verified")
        assert resumed["approval_status"] == "approved"
        assert "6.0%" in resumed["reviewed_summary"]
    finally:
        saver2.close()


def test_atomic_faiss_persist_and_manifest(tmp_path) -> None:
    vs_dir = str(tmp_path / "atomic_vs")
    store1 = FAISSVectorStore(persist_directory=vs_dir)
    store1._embed = deterministic_stub_embed  # type: ignore[method-assign]
    docs = [
        {
            "chunk_id": "SYN-001::0",
            "document_id": "SYN-001",
            "report_id": "SYN-001",
            "section": "Labs",
            "text": "Patient SYN-001 HbA1c is 6.0%.",
        }
    ]
    store1.build_from_documents(docs)
    store1.set_parent_store({"p1": {"document_id": "SYN-001", "text": "Parent HbA1c 6.0%."}})
    store1.persist()

    manifest = store1.get_manifest()
    assert manifest is not None
    assert manifest["format_version"] == "1.0"
    assert manifest["schema_version"] == 28
    assert manifest["document_count"] == 1
    assert not any(f.endswith(".tmp") for f in os.listdir(vs_dir))

    store2 = FAISSVectorStore(persist_directory=vs_dir)
    assert store2.load() is True
    assert store2.document_count == 1
    assert "p1" in store2.parent_store


def test_tenant_api_key_scoping_and_prod_fail_closed(tmp_path, monkeypatch, offline_pipeline) -> None:
    # 1. Fail-closed auth when APP_ENV=production and no API keys configured
    monkeypatch.setenv("APP_ENV", "production")
    monkeypatch.delenv("API_AUTH_KEY", raising=False)
    monkeypatch.delenv("API_AUTH_KEYS", raising=False)
    monkeypatch.delenv("API_AUTH_REQUIRED", raising=False)

    prod_app = create_app(pipeline=offline_pipeline)
    with TestClient(prod_app) as prod_client:
        live = prod_client.get("/health/live")
        assert live.status_code == 200
        q_unauth = prod_client.post("/query", json={"query": "What is SYN-001's HbA1c?"})
        assert q_unauth.status_code == 401
        assert q_unauth.json()["error"] == "AUTH_MISCONFIGURED"

    # 2. Tenant API key scope binding blocks escalation via JSON authorized_patient_ids
    scoped_app = create_app(
        pipeline=offline_pipeline,
        api_keys=["key-syn1", "key-admin"],
        api_key_scopes={"key-syn1": ["SYN-001"]},
        require_auth=True,
    )
    with TestClient(scoped_app) as client:
        ok_res = client.post(
            "/query",
            headers={"X-API-Key": "key-syn1"},
            json={"query": "What is the HbA1c value?", "use_cache": False},
        )
        assert ok_res.status_code == 200
        assert "6.0%" in ok_res.json()["answer"]

        escalate = client.post(
            "/query",
            headers={"X-API-Key": "key-syn1"},
            json={
                "query": "What is SYN-002's LVEF?",
                "authorized_patient_ids": ["SYN-002"],
                "use_cache": False,
            },
        )
        assert escalate.status_code == 403
        assert escalate.json()["detail"]["error"] == "TENANT_SCOPE_FORBIDDEN"

        # Stream endpoint also blocks tenant escalation with 403
        stream_escalate = client.post(
            "/query/stream",
            headers={"X-API-Key": "key-syn1"},
            json={
                "query": "What is SYN-002's LVEF?",
                "authorized_patient_ids": ["SYN-001", "SYN-002"],
                "use_cache": False,
            },
        )
        assert stream_escalate.status_code == 403
