"""
Offline Tests for Day 23 Production Cloud Deployment Controls.

Verifies:
  1. `VECTORSTORE_DIR` and `LOGS_DIR` environment variable path overrides
  2. `AUTO_INGEST_ON_EMPTY=true` startup corpus bootstrap via `maybe_auto_ingest`
  3. Sanitized JSON HTTP 504 (`RAGTimeoutError`) and HTTP 500 handlers (zero traceback/PHI leaks)
  4. `RemoteRAGClient` Streamlit -> FastAPI HTTP bridge + `APP_ENV=production` config helpers
"""
from __future__ import annotations

import os

import httpx
import pytest

from monitoring.rag_logger import RAGObservabilityLogger
from observability.tracer import RequestTracer
from rag.pipeline import RAGPipeline
from retrieval.retrieval_config import RetrievalConfig
from services.async_rag import create_app, maybe_auto_ingest
from services.reliability import RAGTimeoutError
from services.ui_api_client import RemoteRAGClient, get_remote_api_config, is_production_env
from vectorstore.faiss_store import FAISSVectorStore
from tests.conftest import deterministic_stub_embed


def test_env_configurable_storage_and_logs_dirs(tmp_path, monkeypatch):
    custom_vs = str(tmp_path / "cloud_vs")
    custom_logs = str(tmp_path / "cloud_logs")
    monkeypatch.setenv("VECTORSTORE_DIR", custom_vs)
    monkeypatch.setenv("LOGS_DIR", custom_logs)

    store = FAISSVectorStore()
    tracer = RequestTracer()
    logger = RAGObservabilityLogger()

    assert store.persist_directory == custom_vs
    assert os.path.normpath(tracer.log_path) == os.path.normpath(os.path.join(custom_logs, "medical_llmops.jsonl"))
    assert os.path.normpath(logger.log_path) == os.path.normpath(os.path.join(custom_logs, "rag_events.jsonl"))

    # Explicit overrides must always take precedence (preserve temp test fixtures)
    explicit_vs = str(tmp_path / "explicit_vs")
    explicit_store = FAISSVectorStore(persist_directory=explicit_vs)
    assert explicit_store.persist_directory == explicit_vs


def test_auto_ingest_on_empty_bootstrap(tmp_path, monkeypatch, synthetic_corpus_path: str, stub_reranker):
    monkeypatch.setenv("AUTO_INGEST_ON_EMPTY", "true")
    store = FAISSVectorStore(persist_directory=str(tmp_path / "boot_vs"))
    store._embed = deterministic_stub_embed  # type: ignore[method-assign]
    pipeline = RAGPipeline(
        vector_store=store,
        llm=None,
        reranker=stub_reranker,
        chunking_strategy="fixed",
        retrieval_config=RetrievalConfig(mode="hybrid_rrf_rerank", rerank_enabled=True),
        tracer=RequestTracer(log_path=str(tmp_path / "boot_ops.jsonl")),
    )
    assert store.document_count == 0
    did_ingest = maybe_auto_ingest(pipeline, corpus_path=synthetic_corpus_path)
    assert did_ingest is True
    assert store.document_count > 0
    # Second call is a clean no-op when index already populated
    assert maybe_auto_ingest(pipeline, corpus_path=synthetic_corpus_path) is False


@pytest.mark.asyncio
async def test_sanitized_error_handlers_and_app_env(
    tmp_path, monkeypatch, synthetic_corpus_path: str, stub_llm, stub_reranker
):
    monkeypatch.setenv("APP_ENV", "production")
    assert is_production_env() is True

    store = FAISSVectorStore(persist_directory=str(tmp_path / "err_vs"))
    store._embed = deterministic_stub_embed  # type: ignore[method-assign]
    pipeline = RAGPipeline(
        vector_store=store,
        llm=stub_llm,
        reranker=stub_reranker,
        chunking_strategy="fixed",
        retrieval_config=RetrievalConfig(mode="hybrid_rrf_rerank", rerank_enabled=True),
        tracer=RequestTracer(log_path=str(tmp_path / "err_ops.jsonl")),
    )
    pipeline.ingest(synthetic_corpus_path, chunking_strategy="fixed", reset_index=True)

    api = create_app(pipeline=pipeline, api_keys=["cloud-key"], require_auth=True, rate_limit_rpm=60)

    @api.get("/_test/timeout")
    async def _force_timeout():
        raise RAGTimeoutError("Exceeded upstream Groq SLA")

    @api.get("/_test/boom")
    async def _force_unhandled():
        raise RuntimeError("Traceback secret gsk_fake_leaked_token SYN-002 PII")

    async with api.router.lifespan_context(api):
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=api, raise_app_exceptions=False),
            base_url="http://test",
        ) as client:
            hdrs = {"X-API-Key": "cloud-key"}
            t_resp = await client.get("/_test/timeout", headers=hdrs)
            assert t_resp.status_code == 504
            t_json = t_resp.json()
            assert t_json["error"] == "GATEWAY_TIMEOUT"
            assert t_json["request_id"].startswith("req-")

            b_resp = await client.get("/_test/boom", headers=hdrs)
            assert b_resp.status_code == 500
            b_json = b_resp.json()
            assert b_json["error"] == "INTERNAL_SERVER_ERROR"
            assert b_json["request_id"].startswith("req-")
            raw_body = b_resp.text.lower()
            assert "gsk_fake_leaked_token" not in raw_body
            assert "traceback" not in raw_body
            assert "syn-002" not in raw_body

            ready = await client.get("/health/ready")
            assert ready.status_code == 200
            assert ready.json()["app_env"] == "production"


def test_streamlit_remote_api_client_bridge(monkeypatch):
    monkeypatch.setenv("RAG_API_URL", "https://rag-api.example.com/")
    monkeypatch.setenv("RAG_API_KEY", "ui-secret")
    cfg = get_remote_api_config()
    assert cfg["enabled"] is True
    assert cfg["api_url"] == "https://rag-api.example.com"
    assert cfg["has_api_key"] is True

    seen_calls = []

    def _mock_handler(request: httpx.Request) -> httpx.Response:
        seen_calls.append((request.method, request.url.path, request.headers.get("x-api-key")))
        if request.url.path == "/health/ready":
            return httpx.Response(200, json={"ready": True, "checks": {"vector_store": {"indexed_chunks": 17}}})
        if request.url.path == "/query":
            return httpx.Response(200, json={"answer": "SYN-001 HbA1c is 6.0%.", "citations": [], "trace_id": "tr-1"})
        if request.url.path == "/review":
            return httpx.Response(200, json={"approval_status": "approved", "reviewed_summary": "Approved summary"})
        if request.url.path == "/ingest":
            return httpx.Response(200, json={"total_chunks": 17, "files_processed": 1})
        return httpx.Response(404, json={"detail": "not found"})

    rc = RemoteRAGClient(
        base_url=cfg["api_url"],
        api_key="ui-secret",
        transport=httpx.MockTransport(_mock_handler),
    )
    ready = rc.check_ready()
    assert ready["ok"] is True
    q = rc.query(query="What is SYN-001's HbA1c?", authorized_patient_ids=["SYN-001"])
    assert "6.0%" in q["answer"]
    rev = rc.resume_review(thread_id="t1", decision="approved", reviewer="Dr. UI")
    assert rev["approval_status"] == "approved"
    ing = rc.ingest_paths(paths=["data/synthetic_medical_reports.md"])
    assert ing["total_chunks"] == 17
    assert all(k == "ui-secret" for _, _, k in seen_calls)
