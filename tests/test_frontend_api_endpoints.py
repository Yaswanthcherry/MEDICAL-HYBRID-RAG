"""
Offline API tests for the Day 31 Next.js Clinical UI backend endpoints:
- POST /feedback & GET /feedback/summary (PHI/PII scrubbing & rotation)
- POST /ingest/text (clean ingestion + 409 HITL gate on reset_index=True)
- POST /ingest/upload (multipart browser file upload + unsupported extension 422)
- CORSMiddleware headers for http://localhost:3000 even on error responses
"""
from __future__ import annotations

import httpx
import pytest

from cache.redis_cache import RedisSemanticCache
from monitoring.feedback_logger import FeedbackLogger, sanitize_feedback_comment
from monitoring.rag_logger import RAGObservabilityLogger
from observability.tracer import RequestTracer
from rag.pipeline import RAGPipeline
from retrieval.retrieval_config import RetrievalConfig
from services.async_rag import create_app
from tests.conftest import deterministic_stub_embed
from vectorstore.faiss_store import FAISSVectorStore


def test_feedback_comment_sanitization_and_rotation(tmp_path):
    cleaned = sanitize_feedback_comment(
        "Patient SYN-001 Aarav Mehta test@clinic.org +1 555-123-4567 gsk_secret123456"
    )
    assert "SYN-001" not in cleaned
    assert "Aarav" not in cleaned
    assert "test@clinic.org" not in cleaned
    assert "555-123-4567" not in cleaned
    assert "gsk_secret123456" not in cleaned

    log_file = tmp_path / "feedback.jsonl"
    logger = FeedbackLogger(log_path=str(log_file), max_log_bytes=256)
    for i in range(6):
        logger.record(
            helpful=(i % 2 == 0),
            view_mode="patient" if i < 3 else "clinician",
            retrieval_mode="auto",
            mode_used="fast",
            latency_ms=120.0 + i,
            comment=f"Helpful note {i} for SYN-002",
        )

    assert log_file.exists()
    assert (tmp_path / "feedback.jsonl.1").exists()
    summary = logger.summarize()
    assert summary["total_feedback"] == 6
    assert summary["helpful_count"] == 3
    assert summary["not_helpful_count"] == 3
    assert summary["helpfulness_pct"] == 50.0


@pytest.mark.asyncio
async def test_frontend_feedback_upload_ingest_and_cors(
    tmp_path, stub_llm, stub_reranker, monkeypatch
):
    monkeypatch.setenv("LOGS_DIR", str(tmp_path / "logs"))
    store = FAISSVectorStore(persist_directory=str(tmp_path / "faiss_ui"))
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
        api_keys=["ui-test-key"],
        require_auth=False,
        rate_limit_enabled=False,
        require_hitl_for_writes=True,
    )

    async with api.router.lifespan_context(api):
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=api),
            base_url="http://test",
        ) as client:
            headers = {"Origin": "http://localhost:3000"}

            # 1. Text ingest & HITL reset gate + CORS header verification
            blocked_reset = await client.post(
                "/ingest/text",
                headers=headers,
                json={
                    "filename": "note.md",
                    "content": "# Patient: SYN-099\nHbA1c: 5.9%",
                    "reset_index": True,
                },
            )
            assert blocked_reset.status_code == 409
            assert blocked_reset.headers.get("access-control-allow-origin") == "http://localhost:3000"

            ok_text = await client.post(
                "/ingest/text",
                headers=headers,
                json={
                    "filename": "note.md",
                    "content": "# Patient: SYN-099\nHbA1c: 5.9%\nBlood pressure: 118/76 mmHg.",
                    "reset_index": False,
                },
            )
            assert ok_text.status_code == 200
            assert ok_text.headers.get("access-control-allow-origin") == "http://localhost:3000"
            assert ok_text.json()["chunks_added"] >= 1

            # 2. Multipart browser file upload + unsupported extension rejection
            bad_upload = await client.post(
                "/ingest/upload",
                headers=headers,
                files={"file": ("malware.exe", b"binary", "application/octet-stream")},
            )
            assert bad_upload.status_code == 422

            ok_upload = await client.post(
                "/ingest/upload",
                headers=headers,
                files={
                    "file": (
                        "clinical_summary.txt",
                        b"Patient SYN-100 shows normal troponin levels at 3 ng/L.",
                        "text/plain",
                    )
                },
                data={"chunking_strategy": "fixed"},
            )
            assert ok_upload.status_code == 200
            assert ok_upload.json()["filename"] == "clinical_summary.txt"
            assert ok_upload.json()["indexed_chunks"] >= 2

            # 3. Feedback submission & summary
            fb_res = await client.post(
                "/feedback",
                headers=headers,
                json={
                    "helpful": True,
                    "view_mode": "patient",
                    "retrieval_mode": "auto",
                    "mode_used": "fast",
                    "latency_ms": 95.4,
                    "comment": "Clear summary for SYN-099",
                },
            )
            assert fb_res.status_code == 200
            fb_body = fb_res.json()
            assert fb_body["status"] == "recorded"
            assert "SYN-099" not in fb_body["feedback"]["comment"]
            assert fb_body["summary"]["total_feedback"] == 1
            assert fb_body["summary"]["helpful_count"] == 1

            sum_res = await client.get("/feedback/summary", headers=headers)
            assert sum_res.status_code == 200
            assert sum_res.json()["helpfulness_pct"] == 100.0
