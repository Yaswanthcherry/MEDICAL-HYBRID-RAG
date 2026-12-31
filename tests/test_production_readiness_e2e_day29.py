"""
Offline Day 29 Production Readiness E2E & Operational Hygiene Tests:
1. Full E2E lifecycle: /health/ready (503 -> 200) -> 409 destructive gate -> 202 idempotent
   async ingest -> tenant-scoped SSE /query/stream -> HITL pause -> simulated worker restart
   (SQLite jobs + PersistentMemorySaver) -> /review approve -> /export/report 200
2. Lock-safe JSONL size rotation on RequestTracer & RAGObservabilityLogger
3. PersistentMemorySaver thread pruning (`max_threads`) across restarts
4. Offline smoke coverage across agentic, adaptive, and sequential orchestration modes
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

from cache.redis_cache import RedisSemanticCache  # noqa: E402
from monitoring.rag_logger import RAGObservabilityLogger  # noqa: E402
from observability.tracer import RequestTracer  # noqa: E402
from orchestration.checkpointing import create_persistent_checkpointer  # noqa: E402
from orchestration.workflow import MultiAgentMedicalRAG  # noqa: E402
from rag.pipeline import RAGPipeline  # noqa: E402
from retrieval.retrieval_config import RetrievalConfig  # noqa: E402
from services.async_rag import create_app  # noqa: E402
from tests.conftest import StubGroqLLM, deterministic_stub_embed  # noqa: E402
from vectorstore.faiss_store import FAISSVectorStore  # noqa: E402


def test_jsonl_log_rotation_and_checkpoint_thread_pruning(tmp_path) -> None:
    ops_log = str(tmp_path / "medical_llmops.jsonl")
    rag_log = str(tmp_path / "rag_events.jsonl")

    tracer = RequestTracer(log_path=ops_log, max_log_bytes=512)
    logger = RAGObservabilityLogger(log_path=rag_log, max_log_bytes=512)

    for i in range(10):
        tracer.emit_request_trace(
            request_id=f"rot-{i}",
            query=f"What is SYN-001's HbA1c iteration {i}?",
            model="stub",
            total_ms=12.0,
            input_tokens=20,
            output_tokens=10,
            patient_ids=["SYN-001"],
        )
        logger.log_query_event(
            query=f"What is SYN-001's HbA1c iteration {i}?",
            mode="hybrid_rrf_rerank",
            chunking_strategy="fixed",
            retrieval_ms=5.0,
            rerank_ms=2.0,
            llm_ms=5.0,
            total_ms=12.0,
            chunks_returned=2,
        )

    assert os.path.exists(ops_log)
    assert os.path.exists(f"{ops_log}.1")
    assert os.path.exists(rag_log)
    assert os.path.exists(f"{rag_log}.1")

    with open(ops_log, "r", encoding="utf-8") as fh:
        assert "Aarav Mehta" not in fh.read()

    # Checkpoint thread pruning caps retained threads at max_threads=2
    ckpt_db = str(tmp_path / "ckpt_prune.db")
    saver = create_persistent_checkpointer(ckpt_db, max_threads=2)
    try:
        for t_idx in range(4):
            saver.put(
                {"configurable": {"thread_id": f"thr-{t_idx}", "checkpoint_ns": ""}},
                {
                    "v": 1,
                    "id": f"c-{t_idx}",
                    "ts": "2026-12-30T00:00:00Z",
                    "channel_values": {"k": t_idx},
                    "channel_versions": {},
                    "versions_seen": {},
                },
                {"source": "input", "step": 1},
                {},
            )
        assert len(saver.storage) == 2
        assert "thr-0" not in saver.storage
        assert "thr-1" not in saver.storage
        assert "thr-2" in saver.storage
        assert "thr-3" in saver.storage
    finally:
        saver.close()

    saver_reloaded = create_persistent_checkpointer(ckpt_db, max_threads=2)
    try:
        assert set(saver_reloaded.storage.keys()) == {"thr-2", "thr-3"}
    finally:
        saver_reloaded.close()


def test_full_e2e_production_lifecycle_with_restart(
    tmp_path, synthetic_corpus_path: str, stub_reranker
) -> None:
    vs_dir = str(tmp_path / "e2e_vs")
    job_db = str(tmp_path / "e2e_jobs.db")
    ckpt_db = str(tmp_path / "e2e_ckpt.db")
    ops_log = str(tmp_path / "e2e_ops.jsonl")
    rag_log = str(tmp_path / "e2e_rag.jsonl")

    def _build_fresh_pipeline(load_existing: bool = False) -> tuple[RAGPipeline, object]:
        store = FAISSVectorStore(persist_directory=vs_dir)
        store._embed = deterministic_stub_embed  # type: ignore[method-assign]
        if load_existing:
            store.load()
        saver = create_persistent_checkpointer(ckpt_db, max_threads=50)
        p = RAGPipeline(
            vector_store=store,
            llm=StubGroqLLM(),
            reranker=stub_reranker,
            chunking_strategy="fixed",
            retrieval_config=RetrievalConfig(mode="hybrid_rrf_rerank", rerank_enabled=True),
            cache=RedisSemanticCache(embed_fn=deterministic_stub_embed, redis_url=""),
            logger=RAGObservabilityLogger(log_path=rag_log),
            tracer=RequestTracer(log_path=ops_log),
        )
        p.multi_agent = MultiAgentMedicalRAG(pipeline=p, checkpointer=saver)
        if load_existing and store.document_count > 0:
            p.bm25_retriever.index_documents(store._documents)
        return p, saver

    hdrs_syn1 = {"X-API-Key": "tenant-syn1"}

    # Phase 1: Cold start -> empty ready=503 -> HITL write gate 409 -> idempotent ingest 202 -> SSE stream -> HITL pending
    p1, s1 = _build_fresh_pipeline(load_existing=False)
    app1 = create_app(
        pipeline=p1,
        api_keys=["tenant-syn1"],
        api_key_scopes={"tenant-syn1": ["SYN-001"]},
        require_auth=True,
        persist_jobs_path=job_db,
        require_hitl_for_writes=True,
    )
    with TestClient(app1) as c1:
        assert c1.get("/health/live").status_code == 200
        assert c1.get("/health/ready").status_code == 503

        r_409 = c1.post(
            "/ingest/async",
            headers=hdrs_syn1,
            json={"paths": [synthetic_corpus_path], "chunking_strategy": "fixed", "reset_index": True},
        )
        assert r_409.status_code == 409

        r_202 = c1.post(
            "/ingest/async",
            headers={**hdrs_syn1, "X-HITL-Approved": "true", "X-Idempotency-Key": "e2e-day29-ing"},
            json={"paths": [synthetic_corpus_path], "chunking_strategy": "fixed", "reset_index": True},
        )
        assert r_202.status_code == 202
        job_id = r_202.json()["job_id"]

        for _ in range(40):
            js = c1.get(f"/jobs/{job_id}", headers=hdrs_syn1).json()
            if js.get("status") == "completed":
                break
            time.sleep(0.05)
        assert c1.get("/health/ready").status_code == 200

        # Tenant SSE streaming
        with c1.stream(
            "POST",
            "/query/stream",
            headers=hdrs_syn1,
            json={"query": "What is SYN-001's HbA1c?", "use_cache": False},
        ) as sse:
            assert sse.status_code == 200
            raw_sse = sse.read().decode("utf-8")
        assert "6.0%" in raw_sse
        assert c1.app.state.rag_state["active_queries"] == 0

        # Tenant escalation blocked
        esc = c1.post(
            "/query",
            headers=hdrs_syn1,
            json={"query": "What is SYN-002's LVEF?", "authorized_patient_ids": ["SYN-002"]},
        )
        assert esc.status_code == 403

        # Start HITL review thread (pauses pending) & block unapproved export
        tid = "e2e-hitl-restart"
        q_hitl = c1.post(
            "/query",
            headers=hdrs_syn1,
            json={
                "query": "What is SYN-001's HbA1c?",
                "multi_agent_rag": True,
                "require_human_review": True,
                "thread_id": tid,
                "use_cache": False,
            },
        )
        assert q_hitl.status_code == 200
        assert q_hitl.json()["approval_status"] == "pending"
        assert c1.post("/export/report", headers=hdrs_syn1, json={"thread_id": tid}).status_code == 403
    s1.close()

    # Phase 2: Simulated server restart reloading persisted FAISS + SQLite jobs + SQLite HITL checkpoint
    p2, s2 = _build_fresh_pipeline(load_existing=True)
    app2 = create_app(
        pipeline=p2,
        api_keys=["tenant-syn1"],
        api_key_scopes={"tenant-syn1": ["SYN-001"]},
        require_auth=True,
        persist_jobs_path=job_db,
        require_hitl_for_writes=True,
    )
    with TestClient(app2) as c2:
        assert c2.get("/health/ready").status_code == 200
        assert c2.get(f"/jobs/{job_id}", headers=hdrs_syn1).json()["status"] == "completed"

        rev = c2.post(
            "/review",
            headers=hdrs_syn1,
            json={"thread_id": tid, "decision": "approved", "reviewer": "Dr. Release", "notes": "Signed off"},
        )
        assert rev.status_code == 200
        assert rev.json()["approval_status"] == "approved"

        exp = c2.post("/export/report", headers=hdrs_syn1, json={"thread_id": tid, "format": "json"})
        assert exp.status_code == 200
        assert exp.json()["status"] == "exported"
        assert "6.0%" in exp.json()["reviewed_summary"]
    s2.close()


def test_agentic_adaptive_and_sequential_smoke_paths(offline_pipeline) -> None:
    ag_ok = offline_pipeline.run_with_details(
        "What is SYN-001's HbA1c?",
        agentic_rag=True,
        use_cache=False,
        authorized_patient_ids=["SYN-001"],
    )
    assert "6.0%" in ag_ok["answer"]

    ad_ok = offline_pipeline.run_with_details(
        "What is SYN-001's HbA1c?",
        adaptive_rag=True,
        use_cache=False,
    )
    assert "6.0%" in ad_ok["answer"]

    seq_ok = offline_pipeline.run_with_details(
        "What is SYN-001's HbA1c?",
        multi_agent_rag=True,
        parallel_graph=False,
        orchestration_mode="sequential",
        thread_id="e2e-seq-smoke",
        authorized_patient_ids=["SYN-001"],
        use_cache=False,
    )
    assert seq_ok["structured_output"]["status"] == "ok"
    assert "6.0%" in seq_ok["answer"]
