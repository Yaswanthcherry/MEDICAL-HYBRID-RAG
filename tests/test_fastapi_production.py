"""
Offline FastAPI Production Tests (Day 20: Probes, Auth, Size Cap, Rate Limit, Async Jobs & Shutdown).
"""
from __future__ import annotations

import asyncio

import httpx
import pytest

from cache.redis_cache import RedisSemanticCache
from services.async_rag import create_app
from vectorstore.faiss_store import FAISSVectorStore
from tests.conftest import deterministic_stub_embed


@pytest.mark.asyncio
async def test_fastapi_probes_auth_limits_async_jobs_and_shutdown(
    tmp_path, synthetic_corpus_path: str, stub_llm, stub_reranker
):
    from monitoring.rag_logger import RAGObservabilityLogger
    from observability.tracer import RequestTracer
    from rag.pipeline import RAGPipeline
    from retrieval.retrieval_config import RetrievalConfig

    store = FAISSVectorStore(persist_directory=str(tmp_path / "api_faiss"))
    store._embed = deterministic_stub_embed  # type: ignore[method-assign]
    unreachable_redis = "redis://127.0.0.1:6399/0"
    cache = RedisSemanticCache(
        embed_fn=deterministic_stub_embed,
        redis_url=unreachable_redis,
        socket_timeout=0.1,
    )
    pipeline = RAGPipeline(
        vector_store=store,
        llm=stub_llm,
        reranker=stub_reranker,
        chunking_strategy="fixed",
        retrieval_config=RetrievalConfig(mode="hybrid_rrf_rerank", rerank_enabled=True),
        cache=cache,
        logger=RAGObservabilityLogger(log_path=str(tmp_path / "api_rag.jsonl")),
        tracer=RequestTracer(log_path=str(tmp_path / "api_ops.jsonl")),
    )

    api = create_app(
        pipeline=pipeline,
        api_keys=["ci-secret-token"],
        require_auth=True,
        max_request_bytes=4096,
        rate_limit_rpm=8,
        rate_limit_enabled=True,
        redis_url=unreachable_redis,
    )

    async with api.router.lifespan_context(api):
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=api),
            base_url="http://test",
        ) as client:
            live = await client.get("/health/live")
            ready_empty = await client.get("/health/ready")
            assert live.status_code == 200
            assert ready_empty.status_code == 503

            no_auth = await client.post("/query", json={"query": "What is SYN-001's HbA1c?"})
            bad_auth = await client.post(
                "/query",
                headers={"X-API-Key": "wrong"},
                json={"query": "What is SYN-001's HbA1c?"},
            )
            oversized = await client.post(
                "/query",
                headers={"Authorization": "Bearer ci-secret-token"},
                json={"query": "q" * 5000},
            )
            assert no_auth.status_code == 401
            assert bad_auth.status_code == 403
            assert oversized.status_code == 413
            assert no_auth.headers.get("x-content-type-options") == "nosniff"
            assert no_auth.headers.get("x-frame-options") == "DENY"

            hdrs = {"X-API-Key": "ci-secret-token"}
            job_submit = await client.post(
                "/ingest/async",
                headers=hdrs,
                json={"paths": [synthetic_corpus_path], "chunking_strategy": "fixed", "reset_index": True},
            )
            assert job_submit.status_code == 202
            job_id = job_submit.json()["job_id"]

            job_data = {}
            for _ in range(40):
                poll = await client.get(f"/jobs/{job_id}", headers=hdrs)
                if poll.status_code == 200:
                    job_data = poll.json()
                    if job_data.get("status") == "completed":
                        break
                await asyncio.sleep(0.05)
            assert job_data.get("status") == "completed"

            ready_ok = await client.get("/health/ready")
            assert ready_ok.status_code == 200
            assert ready_ok.json()["checks"]["cache"]["backend"] == "memory_fallback"

            q_ok = await client.post(
                "/query",
                headers=hdrs,
                json={
                    "query": "What is SYN-001's HbA1c?",
                    "multi_agent_rag": True,
                    "parallel_graph": True,
                    "thread_id": "ci_api_q1",
                    "authorized_patient_ids": ["SYN-001"],
                },
            )
            assert q_ok.status_code == 200
            assert q_ok.json()["trace_id"]

            metrics_resp = await client.get("/observability/metrics", headers=hdrs)
            assert metrics_resp.status_code == 200

            burst = [await client.get("/jobs", headers=hdrs) for _ in range(10)]
            assert any(r.status_code == 429 for r in burst)

    shutdown_summary = api.state.rag_state["shutdown_summary"]
    assert shutdown_summary["shutting_down"] is True
    assert shutdown_summary["rate_limiter_closed"] is True
    assert shutdown_summary["executor_shutdown"] is True
    assert stub_llm.closed is True
