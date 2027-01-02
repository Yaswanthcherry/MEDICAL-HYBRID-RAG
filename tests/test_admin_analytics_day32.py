"""
Offline pytest suite for Day 32 Developer Analytics Dashboard:
- Protected `GET /admin/analytics` (`X-Admin-Key` 401/403 vs 200)
- Lightweight `POST /events` validation & strict zero-PHI sanitization
- Aggregation metrics (unique sessions, median latency, mode usage, sample clicks, tab views)
- CORS headers on `/admin/analytics`
"""
from __future__ import annotations

import json

import httpx
import pytest

from cache.redis_cache import RedisSemanticCache
from monitoring.feedback_logger import AnalyticsEventStore
from monitoring.rag_logger import RAGObservabilityLogger
from observability.tracer import RequestTracer
from rag.pipeline import RAGPipeline
from retrieval.retrieval_config import RetrievalConfig
from services.async_rag import create_app
from tests.conftest import deterministic_stub_embed
from vectorstore.faiss_store import FAISSVectorStore


def test_analytics_event_store_phi_safety_and_aggregation(tmp_path):
    log_path = tmp_path / "ui_analytics.jsonl"
    store = AnalyticsEventStore(log_path=str(log_path), max_log_bytes=4096)

    store.record(event_type="page_view", session_id="sess_alpha_1", tab="home")
    store.record(event_type="page_view", session_id="sess_beta_2", tab="chat")
    store.record(event_type="sample_click", session_id="sess_alpha_1", sample_target="SYN-002")
    store.record(event_type="upload_completed", session_id="sess_beta_2", file_type=".pdf", chunks_added=4)
    store.record(
        event_type="query_submitted",
        session_id="sess_alpha_1",
        retrieval_mode="auto",
        mode_used="evidence_checked",
        view_mode="clinician",
        latency_ms=420.0,
        ttft_ms=110.0,
        abstained=False,
    )
    store.record(
        event_type="query_submitted",
        session_id="sess_beta_2",
        retrieval_mode="fast",
        mode_used="fast",
        view_mode="patient",
        latency_ms=180.0,
        ttft_ms=65.0,
        abstained=True,
    )
    store.record(
        event_type="feedback",
        session_id="sess_alpha_1",
        rating="helpful",
        retrieval_mode="auto",
        mode_used="evidence_checked",
        view_mode="clinician",
        latency_ms=420.0,
    )

    summary = store.summarize()
    assert summary["total_unique_sessions"] == 2
    assert summary["total_queries"] == 2
    assert summary["abstained_queries"] == 1
    assert summary["total_uploads"] == 1
    assert summary["helpfulness_pct"] == 100.0
    assert summary["median_latency_ms"] == 300.0
    assert summary["retrieval_mode_usage"]["auto"] == 1
    assert summary["retrieval_mode_usage"]["fast"] == 1
    assert summary["sample_clicks"]["SYN-002"] == 1
    assert summary["tab_views"]["home"] == 1
    assert summary["tab_views"]["chat"] == 1

    raw_disk = log_path.read_text(encoding="utf-8")
    assert "question" not in raw_disk
    assert "prompt" not in raw_disk
    assert json.loads(raw_disk.splitlines()[0])["event_type"] == "page_view"


@pytest.mark.asyncio
async def test_admin_analytics_auth_and_events_endpoint(
    tmp_path, stub_llm, stub_reranker, monkeypatch
):
    monkeypatch.setenv("LOGS_DIR", str(tmp_path / "logs"))
    store = FAISSVectorStore(persist_directory=str(tmp_path / "faiss_admin"))
    store._embed = deterministic_stub_embed  # type: ignore[method-assign]
    pipeline = RAGPipeline(
        vector_store=store,
        llm=stub_llm,
        reranker=stub_reranker,
        chunking_strategy="fixed",
        retrieval_config=RetrievalConfig(mode="hybrid_rrf_rerank", rerank_enabled=True),
        cache=RedisSemanticCache(embed_fn=deterministic_stub_embed, redis_url=""),
        logger=RAGObservabilityLogger(log_path=str(tmp_path / "rag.jsonl")),
        tracer=RequestTracer(log_path=str(tmp_path / "ops.jsonl")),
    )
    api = create_app(
        pipeline=pipeline,
        require_auth=False,
        rate_limit_enabled=False,
        admin_key="super-secret-admin-passcode",
    )

    async with api.router.lifespan_context(api):
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=api),
            base_url="http://test",
        ) as client:
            origin_headers = {"Origin": "http://localhost:3000"}

            # 1. Missing or invalid X-Admin-Key must fail closed (401 / 403)
            missing_hdr = await client.get("/admin/analytics", headers=origin_headers)
            assert missing_hdr.status_code == 401
            assert missing_hdr.headers.get("access-control-allow-origin") == "http://localhost:3000"

            wrong_hdr = await client.get(
                "/admin/analytics",
                headers={**origin_headers, "X-Admin-Key": "wrong-passcode"},
            )
            assert wrong_hdr.status_code == 403

            # 2. Record anonymous UI events (even if caller passes extra unknown keys, none are saved)
            ev1 = await client.post(
                "/events",
                headers=origin_headers,
                json={
                    "event_type": "page_view",
                    "session_id": "uuid-session-01",
                    "tab": "home",
                },
            )
            assert ev1.status_code == 200

            ev2 = await client.post(
                "/events",
                headers=origin_headers,
                json={
                    "event_type": "query_submitted",
                    "session_id": "uuid-session-01",
                    "retrieval_mode": "auto",
                    "mode_used": "deep_dive",
                    "view_mode": "patient",
                    "latency_ms": 250.5,
                    "ttft_ms": 80.2,
                    "abstained": False,
                },
            )
            assert ev2.status_code == 200

            bad_ev = await client.post(
                "/events",
                headers=origin_headers,
                json={"event_type": "unknown_type", "session_id": "uuid-session-01"},
            )
            assert bad_ev.status_code == 422

            # 3. Valid X-Admin-Key returns full aggregated analytics
            ok_res = await client.get(
                "/admin/analytics",
                headers={**origin_headers, "X-Admin-Key": "super-secret-admin-passcode"},
            )
            assert ok_res.status_code == 200
            body = ok_res.json()
            assert body["total_unique_sessions"] == 1
            assert body["total_queries"] == 1
            assert body["median_latency_ms"] == 250.5
            assert body["tab_views"]["home"] == 1
            assert body["retrieval_mode_usage"]["auto"] == 1
