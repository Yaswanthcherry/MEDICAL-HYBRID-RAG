"""
Day 24 Performance Optimization & Scalability Benchmark (`benchmark_day24_performance.py`).

Measures completely offline (zero Groq/HuggingFace/Redis downloads):
  1. Full re-ingest vs. Day 24 incremental content-hash deduplication (embed count, time, memory)
  2. Cold vs. Warm Semantic Cache stage latency (retrieval/rerank/generation P50 & P95 + req/s)
  3. ID-less query ACL cache isolation (caller scope A vs. caller scope B -> 0 leaks)
  4. Concurrent `/query` backpressure (`MAX_CONCURRENT_QUERIES=2` under burst load -> 200 + 503)

Saves structured report to `scratch/benchmark_day24_performance.json`.
"""
from __future__ import annotations

import asyncio
import json
import os
import sys
import tempfile
import time
import tracemalloc
from typing import Any, Dict, List

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("TQDM_DISABLE", "1")

import httpx

ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
APP_DIR = os.path.join(ROOT_DIR, "app")
if APP_DIR not in sys.path:
    sys.path.insert(0, APP_DIR)
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from cache.redis_cache import RedisSemanticCache  # noqa: E402
from ingestion.batch_processor import BatchDocumentProcessor  # noqa: E402
from observability.metrics import MetricsAggregator  # noqa: E402
from observability.tracer import RequestTracer  # noqa: E402
from rag.pipeline import RAGPipeline  # noqa: E402
from retrieval.reranker import CrossEncoderReranker  # noqa: E402
from retrieval.retrieval_config import RetrievalConfig  # noqa: E402
from services.async_rag import create_app  # noqa: E402
from vectorstore.faiss_store import FAISSVectorStore  # noqa: E402
from tests.conftest import StubCrossEncoderModel, StubGroqLLM, deterministic_stub_embed  # noqa: E402


async def run_benchmark() -> Dict[str, Any]:
    corpus_path = os.path.join(ROOT_DIR, "data", "synthetic_medical_reports.md")

    with tempfile.TemporaryDirectory() as tmpdir:
        embed_counter = {"batches": 0, "texts": 0}

        def _tracked_embed(texts: List[str], batch_size: int = 32):
            embed_counter["batches"] += 1
            embed_counter["texts"] += len(texts)
            return deterministic_stub_embed(texts, batch_size=batch_size)

        # Simulated LLM work time (~120 ms) so cold vs cached P50/P95 and concurrency are meaningful offline
        def _timed_llm(prompt: str) -> str:
            time.sleep(0.12)
            return StubGroqLLM._default_response(prompt)

        store = FAISSVectorStore(persist_directory=os.path.join(tmpdir, "vs"))
        store._embed = _tracked_embed  # type: ignore[method-assign]
        tracer = RequestTracer(log_path=os.path.join(tmpdir, "ops.jsonl"))
        cache = RedisSemanticCache(embed_fn=_tracked_embed, redis_url="")
        pipeline = RAGPipeline(
            vector_store=store,
            llm=StubGroqLLM(custom_fn=_timed_llm),
            reranker=CrossEncoderReranker(model=StubCrossEncoderModel()),
            chunking_strategy="fixed",
            retrieval_config=RetrievalConfig(mode="hybrid_rrf_rerank", rerank_enabled=True),
            cache=cache,
            tracer=tracer,
        )
        bp = BatchDocumentProcessor(batch_size=32, max_workers=2)

        # ── 1. Full Initial Ingest vs Incremental Deduplicated Re-Ingest ───────────
        tracemalloc.start()
        t_ing1 = time.perf_counter()
        rep_initial = bp.ingest_paths(pipeline, [corpus_path], chunking_strategy="fixed", reset_index=True)
        ing1_ms = round((time.perf_counter() - t_ing1) * 1000.0, 2)
        _, peak_ing1 = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        embeds_initial = dict(embed_counter)

        embed_counter["batches"] = 0
        embed_counter["texts"] = 0
        t_ing2 = time.perf_counter()
        rep_reingest = bp.ingest_paths(pipeline, [corpus_path], chunking_strategy="fixed", reset_index=False)
        ing2_ms = round((time.perf_counter() - t_ing2) * 1000.0, 2)
        embeds_reingest = dict(embed_counter)

        # ── 2. Cold vs Warm Cache Stage Latencies & Throughput ─────────────────────
        queries = [
            "What is SYN-001's HbA1c?",
            "What is SYN-002's LVEF?",
            "Which organism was isolated from SYN-003's sputum culture?",
            "What was SYN-001's fasting plasma glucose?",
            "What were SYN-002's ECG findings?",
        ]

        tracemalloc.start()
        t_cold0 = time.perf_counter()
        for idx, q in enumerate(queries):
            pipeline.run_with_details(
                q,
                multi_agent_rag=True,
                parallel_graph=True,
                use_cache=True,
                thread_id=f"cold_{idx}",
                authorized_patient_ids=["SYN-001", "SYN-002", "SYN-003"],
            )
        cold_wall_ms = round((time.perf_counter() - t_cold0) * 1000.0, 2)
        _, peak_cold = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        cold_metrics = MetricsAggregator(tracer).summarize()

        # Reset tracer cleanly for warm-cache window measurement
        warm_tracer = RequestTracer(log_path=os.path.join(tmpdir, "ops_warm.jsonl"))
        pipeline.tracer = warm_tracer
        t_warm0 = time.perf_counter()
        for idx, q in enumerate(queries):
            # Repeat under standard path with matching fingerprint OR reuse threadless cache path
            pipeline.run_with_details(
                q,
                multi_agent_rag=False,
                use_cache=True,
            )
        # Second pass guarantees 5/5 exact/semantic cache hits on standard path
        t_hit0 = time.perf_counter()
        for q in queries:
            pipeline.run_with_details(q, multi_agent_rag=False, use_cache=True)
        hit_wall_ms = round((time.perf_counter() - t_hit0) * 1000.0, 2)
        warm_all = MetricsAggregator(warm_tracer).summarize()

        # ── 3. ACL-Scoped Cache Isolation on ID-less Query ─────────────────────────
        idless_q = "Summarize recent abnormal clinical markers."
        fp_scope_ab = pipeline.get_corpus_fingerprint(authorized_patient_ids=["SYN-001", "SYN-002"])
        fp_scope_a = pipeline.get_corpus_fingerprint(authorized_patient_ids=["SYN-001"])
        cache.set(
            query=idless_q,
            answer="SYN-002 Troponin 4 ng/L.",
            corpus_fingerprint=fp_scope_ab,
            authorized_patient_ids=["SYN-001", "SYN-002"],
        )
        cross_acl_hit = cache.get(
            query=idless_q,
            corpus_fingerprint=fp_scope_a,
            authorized_patient_ids=["SYN-001"],
        )
        same_acl_hit = cache.get(
            query=idless_q,
            corpus_fingerprint=fp_scope_ab,
            authorized_patient_ids=["SYN-001", "SYN-002"],
        )

        # ── 4. Concurrent Backpressure (MAX_CONCURRENT_QUERIES=2 under 6x burst) ───
        api = create_app(
            pipeline=pipeline,
            api_keys=["d24-key"],
            require_auth=True,
            rate_limit_rpm=200,
            max_concurrent_queries=2,
            query_queue_timeout_s=0.05,
        )
        async with api.router.lifespan_context(api):
            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app=api),
                base_url="http://test",
            ) as client:
                hdrs = {"X-API-Key": "d24-key"}
                burst = await asyncio.gather(
                    *[
                        client.post(
                            "/query",
                            headers=hdrs,
                            json={"query": f"Check SYN-001 glucose variant {i}", "use_cache": False},
                        )
                        for i in range(6)
                    ]
                )
                health_info = (await client.get("/health")).json()

        burst_statuses = [r.status_code for r in burst]
        return {
            "incremental_ingestion": {
                "initial_chunks": rep_initial["total_chunks"],
                "initial_added": rep_initial["chunks_added"],
                "initial_embed_texts": embeds_initial["texts"],
                "initial_ms": ing1_ms,
                "reingest_added": rep_reingest["chunks_added"],
                "reingest_skipped_unchanged": rep_reingest["skipped_unchanged"],
                "reingest_embed_texts": embeds_reingest["texts"],
                "reingest_ms": ing2_ms,
                "final_vectorstore_count": store.document_count,
                "ingest_peak_kb": round(peak_ing1 / 1024.0, 2),
            },
            "cold_multi_agent": {
                "requests": len(queries),
                "wall_ms": cold_wall_ms,
                "throughput_rps": round(len(queries) / max(cold_wall_ms / 1000.0, 1e-6), 2),
                "latency_ms": cold_metrics["latency_ms"],
                "stage_latency_ms": cold_metrics["stage_latency_ms"],
                "peak_memory_kb": round(peak_cold / 1024.0, 2),
            },
            "warm_cache_repeat": {
                "requests": len(queries),
                "hit_pass_wall_ms": hit_wall_ms,
                "throughput_rps": round(len(queries) / max(hit_wall_ms / 1000.0, 1e-6), 2),
                "cache_hit_rate_pct": warm_all["cache_hit_rate_pct"],
                "stage_latency_ms": warm_all["stage_latency_ms"],
            },
            "acl_cache_isolation": {
                "cross_acl_leak": cross_acl_hit is not None,
                "same_acl_hit": same_acl_hit is not None,
            },
            "concurrency_backpressure": {
                "max_concurrent_queries": 2,
                "burst_size": len(burst_statuses),
                "statuses": burst_statuses,
                "http_200_count": burst_statuses.count(200),
                "http_503_count": burst_statuses.count(503),
                "rejected_busy_counter": health_info.get("rejected_busy", 0),
            },
        }


def main() -> None:
    report = asyncio.run(run_benchmark())
    out_path = os.path.join(ROOT_DIR, "scratch", "benchmark_day24_performance.json")
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=2)
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
