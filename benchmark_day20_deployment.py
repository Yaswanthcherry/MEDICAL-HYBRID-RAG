"""
Day 20 Deployment & Scaling Benchmark (`benchmark_day20_deployment.py`).

Verifies all Day 20 production capabilities plus Day 15/16/19 regression safety:
  1. Split health probes: /health/live (200 even empty) vs /health/ready (503 empty -> 200 ready)
  2. API key auth (401 missing, 403 wrong, 200 valid X-API-Key/Bearer) + security headers
  3. Request body size limit (MAX_REQUEST_BYTES -> HTTP 413)
  4. Rate limiting (SlidingWindowRateLimiter -> 429 + Retry-After headers)
  5. Redis unreachable fallback (REDIS_URL -> clean in-memory fallback for cache & rate limiter)
  6. Async background ingestion job queue (POST /ingest/async -> 202 -> poll GET /jobs/{id})
  7. Concurrent /query execution (shared timeout executor + httpx pool) + Day 16/19 telemetry
  8. Graceful FastAPI lifespan shutdown (drains jobs, closes rate limiter/Redis/Groq/Neo4j/executor)
  9. Day 15 MCP read-only server regression sanity & PHI-safe JSONL check

Saves structured results to `scratch/benchmark_day20_deployment.json`.
"""
from __future__ import annotations

import asyncio
import json
import os
import sys
import tempfile
import time
from typing import Any, Dict, List

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("TQDM_DISABLE", "1")

import httpx
from dotenv import load_dotenv

ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
APP_DIR = os.path.join(ROOT_DIR, "app")
if APP_DIR not in sys.path:
    sys.path.insert(0, APP_DIR)
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

load_dotenv(os.path.join(ROOT_DIR, ".env"))

from app.mcp.medical_mcp_server import get_report_test_results  # noqa: E402
from cache.redis_cache import RedisSemanticCache  # noqa: E402
from llm.groq_llm import GroqLLM  # noqa: E402
from monitoring.rag_logger import RAGObservabilityLogger  # noqa: E402
from observability.tracer import RequestTracer  # noqa: E402
from rag.pipeline import RAGPipeline  # noqa: E402
from retrieval.reranker import CrossEncoderReranker  # noqa: E402
from retrieval.retrieval_config import RetrievalConfig  # noqa: E402
from services.async_rag import create_app  # noqa: E402
from vectorstore.faiss_store import FAISSVectorStore  # noqa: E402


async def run_suite() -> Dict[str, Any]:
    api_key = os.getenv("GROQ_API_KEY", "")
    corpus_path = os.path.join(ROOT_DIR, "data", "synthetic_medical_reports.md")
    log_path = os.path.join(ROOT_DIR, "logs", "medical_llmops.jsonl")
    unreachable_redis = "redis://127.0.0.1:6399/0"

    start_line = 0
    if os.path.exists(log_path):
        with open(log_path, "r", encoding="utf-8") as fh:
            start_line = sum(1 for ln in fh if ln.strip())

    with tempfile.TemporaryDirectory() as tmpdir:
        store = FAISSVectorStore(persist_directory=tmpdir)
        llm = (
            GroqLLM(api_key=api_key, model="llama-3.3-70b-versatile", temperature=0.1, max_tokens=1024)
            if api_key
            else None
        )
        reranker = CrossEncoderReranker()
        # Force unreachable Redis URL to explicitly verify graceful fallback + pool teardown
        cache = RedisSemanticCache(
            embed_fn=store._embed,
            redis_url=unreachable_redis,
            similarity_threshold=0.90,
            socket_timeout=0.3,
        )
        tracer = RequestTracer(log_path=log_path)
        rag_logger = RAGObservabilityLogger()
        cfg = RetrievalConfig(
            mode="hybrid_rrf_rerank",
            dense_top_k=15,
            bm25_top_k=15,
            final_top_k=5,
            rerank_top_k=5,
            rrf_k=60,
            rerank_enabled=True,
        )
        pipeline = RAGPipeline(
            vector_store=store,
            llm=llm,
            chunking_strategy="contextual",
            reranker=reranker,
            retrieval_config=cfg,
            cache=cache,
            logger=rag_logger,
            tracer=tracer,
        )

        # ── Suite A: Protected App Security, Size Cap, Rate Limit & Async Jobs ──
        api_sec = create_app(
            pipeline=pipeline,
            api_keys=["day20-test-secret"],
            require_auth=True,
            max_request_bytes=4096,
            rate_limit_rpm=10,
            rate_limit_enabled=True,
            redis_url=unreachable_redis,
        )
        async with api_sec.router.lifespan_context(api_sec):
            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app=api_sec),
                base_url="http://test",
            ) as client:
                # 1. Empty store probes: live=200, ready=503
                live_empty = await client.get("/health/live")
                ready_empty = await client.get("/health/ready")

                # 2. Auth checks (401 missing, 403 wrong)
                no_auth = await client.post("/query", json={"query": "What is SYN-001's HbA1c?"})
                bad_auth = await client.post(
                    "/query",
                    headers={"X-API-Key": "wrong-key"},
                    json={"query": "What is SYN-001's HbA1c?"},
                )

                # 3. Payload size cap (413)
                oversized = await client.post(
                    "/query",
                    headers={"X-API-Key": "day20-test-secret"},
                    json={"query": "x" * 5000},
                )

                # 4. Async background ingestion (202 -> poll /jobs/{job_id})
                auth_headers = {"Authorization": "Bearer day20-test-secret"}
                async_ingest = await client.post(
                    "/ingest/async",
                    headers=auth_headers,
                    json={
                        "paths": [corpus_path],
                        "chunking_strategy": "contextual",
                        "batch_size": 32,
                        "reset_index": True,
                    },
                )
                job_id = async_ingest.json()["job_id"]
                job_state = async_ingest.json()
                for _ in range(120):
                    poll = await client.get(f"/jobs/{job_id}", headers=auth_headers)
                    job_state = poll.json()
                    if job_state.get("status") in ("completed", "failed", "cancelled"):
                        break
                    await asyncio.sleep(0.25)

                ready_after = await client.get("/health/ready")

                # 5. Rate-limit check (rpm=4; prior authenticated non-exempt calls: async_ingest + N polls + query burst)
                # Spin a fresh small limiter app or exhaust remaining rpm budget cleanly
                rl_statuses: List[int] = []
                for _ in range(12):
                    r = await client.get("/jobs", headers=auth_headers)
                    rl_statuses.append(r.status_code)

        sec_shutdown = api_sec.state.rag_state.get("shutdown_summary")

        # ── Suite B: Concurrent Query Pooling, Warm Cache, Day 16/19 & Graceful Teardown ──
        # Re-create store + pipeline or reuse indexed chunks if open; re-create cleanly because lifespan closed clients
        store2 = FAISSVectorStore(persist_directory=tmpdir)
        store2.load()
        llm2 = (
            GroqLLM(api_key=api_key, model="llama-3.3-70b-versatile", temperature=0.1, max_tokens=1024)
            if api_key
            else None
        )
        cache2 = RedisSemanticCache(embed_fn=store2._embed, redis_url=unreachable_redis, socket_timeout=0.3)
        pipeline2 = RAGPipeline(
            vector_store=store2,
            llm=llm2,
            chunking_strategy="contextual",
            reranker=reranker,
            retrieval_config=cfg,
            cache=cache2,
            logger=rag_logger,
            tracer=tracer,
        )
        if not pipeline2.bm25_retriever.documents and store2._documents:
            pipeline2.bm25_retriever.index_documents(store2._documents)

        api_load = create_app(
            pipeline=pipeline2,
            api_keys=["day20-load-key"],
            require_auth=True,
            rate_limit_rpm=60,
            redis_url=unreachable_redis,
        )
        t_conc0 = time.perf_counter()
        async with api_load.router.lifespan_context(api_load):
            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app=api_load),
                base_url="http://test",
            ) as client2:
                hdrs = {"X-API-Key": "day20-load-key"}
                reqs = [
                    client2.post(
                        "/query",
                        headers=hdrs,
                        json={
                            "query": "What is SYN-001's HbA1c?",
                            "multi_agent_rag": True,
                            "parallel_graph": True,
                            "thread_id": "d20_c1",
                            "authorized_patient_ids": ["SYN-001"],
                        },
                    ),
                    client2.post(
                        "/query",
                        headers=hdrs,
                        json={
                            "query": "What is SYN-002's LVEF?",
                            "multi_agent_rag": True,
                            "parallel_graph": True,
                            "thread_id": "d20_c2",
                            "authorized_patient_ids": ["SYN-002"],
                        },
                    ),
                    client2.post(
                        "/query",
                        headers=hdrs,
                        json={
                            "query": "What was SYN-002's coronary angiography result?",
                            "multi_agent_rag": True,
                            "parallel_graph": True,
                            "thread_id": "d20_c3",
                            "authorized_patient_ids": ["SYN-002"],
                        },
                    ),
                    client2.post(
                        "/query",
                        headers=hdrs,
                        json={
                            "query": "What was Patient SYN-003's sputum culture organism?",
                            "multi_agent_rag": False,
                            "use_cache": True,
                        },
                    ),
                ]
                conc_resps = await asyncio.gather(*reqs)
                obs_metrics_resp = await client2.get("/observability/metrics", headers=hdrs)
        conc_wall_ms = round((time.perf_counter() - t_conc0) * 1000.0, 2)
        load_shutdown = api_load.state.rag_state.get("shutdown_summary")

        # Day 15 MCP regression check
        mcp_ok_raw = get_report_test_results("SYN-001", authorized_patient_ids=["SYN-001"])
        mcp_ok = json.loads(mcp_ok_raw) if isinstance(mcp_ok_raw, str) else mcp_ok_raw
        mcp_denied_raw = get_report_test_results("SYN-002", authorized_patient_ids=["SYN-001"])
        mcp_denied = json.loads(mcp_denied_raw) if isinstance(mcp_denied_raw, str) else mcp_denied_raw

        # PHI audit on new JSONL records
        new_lines = []
        if os.path.exists(log_path):
            with open(log_path, "r", encoding="utf-8") as fh:
                new_lines = [ln.strip() for ln in fh if ln.strip()][start_line:]
        phi_probes = ["Aarav Mehta", "Nila Raman", "Dev Iyer", "gsk_", "What is SYN-001's HbA1c?"]
        leaks = [p for ln in new_lines for p in phi_probes if p.lower() in ln.lower()]

        conc_summary = []
        for idx, resp in enumerate(conc_resps):
            body = resp.json() if resp.status_code == 200 else {}
            s_out = body.get("structured_output") or {}
            conc_summary.append({
                "idx": idx,
                "status_code": resp.status_code,
                "trace_id": body.get("trace_id"),
                "prompt_version": body.get("prompt_version"),
                "structured_status": s_out.get("status") if isinstance(s_out, dict) else None,
                "latency_ms": body.get("latency_ms"),
            })

        return {
            "health_probes": {
                "live_empty_status": live_empty.status_code,
                "ready_empty_status": ready_empty.status_code,
                "ready_after_ingest_status": ready_after.status_code,
                "ready_after_ingest_body": ready_after.json(),
            },
            "security_and_limits": {
                "missing_auth_status": no_auth.status_code,
                "wrong_auth_status": bad_auth.status_code,
                "oversized_payload_status": oversized.status_code,
                "security_headers_present": {
                    "x-content-type-options": ready_after.headers.get("x-content-type-options"),
                    "x-frame-options": ready_after.headers.get("x-frame-options"),
                    "referrer-policy": ready_after.headers.get("referrer-policy"),
                    "cache-control": ready_after.headers.get("cache-control"),
                },
            },
            "rate_limiter_and_redis_fallback": {
                "redis_cache_fallback_backend": cache2.stats().get("backend"),
                "burst_statuses_rpm4": rl_statuses,
                "rate_limit_triggered_429": 429 in rl_statuses,
            },
            "async_background_ingest": {
                "submit_status": async_ingest.status_code,
                "job_id": job_id,
                "final_status": job_state.get("status"),
                "duration_ms": job_state.get("duration_ms"),
                "chunks_indexed": (job_state.get("result") or {}).get("total_chunks"),
            },
            "concurrent_query_pooling": {
                "concurrent_requests": len(conc_resps),
                "all_http_200": all(r.status_code == 200 for r in conc_resps),
                "wall_clock_ms": conc_wall_ms,
                "responses": conc_summary,
                "observability_metrics_status": obs_metrics_resp.status_code,
            },
            "graceful_shutdown": {
                "sec_app_shutdown": sec_shutdown,
                "load_app_shutdown": load_shutdown,
            },
            "regressions": {
                "mcp_syn001_status": mcp_ok.get("status"),
                "mcp_acl_denied_status": mcp_denied.get("status"),
                "phi_new_jsonl_lines": len(new_lines),
                "phi_leaks": leaks,
                "phi_safe": len(leaks) == 0,
            },
        }


def main() -> None:
    print("=" * 104)
    print("DAY 20 BENCHMARK — PRODUCTION DEPLOYMENT, SCALING, SECURITY & GRACEFUL SHUTDOWN")
    print("=" * 104, flush=True)
    report = asyncio.run(run_suite())
    out_path = os.path.join(ROOT_DIR, "scratch", "benchmark_day20_deployment.json")
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=2)
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
