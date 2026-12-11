"""
Day 7 Production-Ready RAG Benchmark & Verification Suite.

Evaluates and verifies:
1. Guardrails:
   - Patient/entity isolation in SemanticCache (SYN-001 vs SYN-002 never collide)
   - Corpus fingerprint invalidation on document or config mutation
   - Input validation (FastAPI HTTP 422 for empty query, bad mode, out-of-bounds top_k)
   - PHI-safe JSONL logging (raw clinical queries & API keys absent from logs/rag_events.jsonl)
2. Batch Document Ingestion (`BatchDocumentProcessor`):
   - Concurrent multi-file chunking + batched embedding (`batch_size=32`)
   - Graceful skip of corrupted files without crashing the batch
   - Throughput metrics (`docs/sec`, `chunks/sec`, parse/embed latency breakdown)
3. Cache Performance Comparison (15 clinical queries: 5 unique + 5 exact repeats + 5 paraphrases):
   - Mode A: No Cache
   - Mode B: Exact-Match Cache
   - Mode C: Semantic Cache (`similarity_threshold=0.90`)
   Measures Avg Latency, P50/P95 Latency, Cache Hit Rate, and Error Rate.
4. Concurrent Async FastAPI Load Test (`httpx.AsyncClient` + ASGI):
   - Concurrency = 5 and Concurrency = 10 against `POST /query` & `GET /health`
   - Measures throughput (req/s), Avg/P95 latency, cache hit rate, and error rate.

Results are saved to `scratch/benchmark_day7_results.json`.
"""
from __future__ import annotations

import asyncio
import json
import os
import shutil
import sys
import tempfile
import time
from typing import Any, Dict, List

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

import httpx
from dotenv import load_dotenv

ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
APP_DIR = os.path.join(ROOT_DIR, "app")
if APP_DIR not in sys.path:
    sys.path.insert(0, APP_DIR)

load_dotenv(os.path.join(ROOT_DIR, ".env"))

from cache.semantic_cache import ExactMatchCache, SemanticCache  # noqa: E402
from ingestion.batch_processor import BatchDocumentProcessor  # noqa: E402
from llm.groq_llm import GroqLLM  # noqa: E402
from monitoring.rag_logger import RAGObservabilityLogger  # noqa: E402
from rag.pipeline import RAGPipeline  # noqa: E402
from retrieval.reranker import CrossEncoderReranker  # noqa: E402
from retrieval.retrieval_config import RetrievalConfig  # noqa: E402
from services.async_rag import create_app  # noqa: E402
from vectorstore.faiss_store import FAISSVectorStore  # noqa: E402


BENCHMARK_QUERIES: List[str] = [
    # 4 unique core clinical queries
    "What is SYN-001's HbA1c?",
    "Which organism was isolated from SYN-003's sputum culture?",
    "What was SYN-002's troponin level after three hours?",
    "What is SYN-001's LDL cholesterol level?",
    # 4 exact repeats
    "What is SYN-001's HbA1c?",
    "Which organism was isolated from SYN-003's sputum culture?",
    "What was SYN-002's troponin level after three hours?",
    "What is SYN-001's LDL cholesterol level?",
    # 4 paraphrased repeats (different wording, same clinical intent & patient ID)
    "What is SYN-001's HbA1c level?",
    "What organism was isolated from SYN-003's sputum culture?",
    "What was SYN-002's troponin value at three hours?",
    "What is the LDL cholesterol level of SYN-001?",
]


def _percentile(values: List[float], p: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = (len(ordered) - 1) * (p / 100.0)
    lo = int(idx)
    hi = min(lo + 1, len(ordered) - 1)
    frac = idx - lo
    return round(ordered[lo] * (1.0 - frac) + ordered[hi] * frac, 2)


def run_cache_suite(
    mode_name: str,
    pipeline: RAGPipeline,
    cfg: RetrievalConfig,
    use_cache: bool,
    queries: List[str],
) -> Dict[str, Any]:
    latencies: List[float] = []
    hits = 0
    errors = 0
    per_query: List[Dict[str, Any]] = []

    if pipeline.cache is not None:
        pipeline.cache.clear()
        pipeline.cache.cache_hits = 0
        pipeline.cache.cache_misses = 0

    for idx, q in enumerate(queries, 1):
        try:
            res = pipeline.run_with_details(
                query=q,
                config=cfg,
                chunking_strategy="contextual",
                use_cache=use_cache,
            )
            lat_ms = float(res["latency_ms"]["total_ms"])
            latencies.append(lat_ms)
            if res["cache_hit"]:
                hits += 1
            else:
                time.sleep(4.0)  # Spread uncached requests outside timed span so Groq 8K TPM stays unthrottled
            print(
                f"  [{mode_name}] Q{idx:02d}/{len(queries)} | hit={res['cache_hit']} "
                f"({res['cache_type'] or 'miss'}) | total={lat_ms:.1f} ms | llm={res['latency_ms']['llm_ms']:.1f} ms",
                flush=True,
            )
            per_query.append({
                "index": idx,
                "cache_hit": res["cache_hit"],
                "cache_type": res["cache_type"],
                "cache_similarity": res["cache_similarity"],
                "total_ms": lat_ms,
                "llm_ms": res["latency_ms"]["llm_ms"],
            })
        except Exception as exc:
            errors += 1
            per_query.append({
                "index": idx,
                "cache_hit": False,
                "error": type(exc).__name__,
                "total_ms": 0.0,
            })

    total_n = len(queries)
    avg_ms = round(sum(latencies) / max(1, len(latencies)), 2)
    return {
        "mode": mode_name,
        "total_queries": total_n,
        "cache_hits": hits,
        "cache_hit_rate_pct": round((hits / total_n) * 100.0, 1),
        "avg_latency_ms": avg_ms,
        "p50_latency_ms": _percentile(latencies, 50),
        "p95_latency_ms": _percentile(latencies, 95),
        "error_count": errors,
        "error_rate_pct": round((errors / total_n) * 100.0, 1),
        "per_query": per_query,
    }


async def run_async_tests(
    pipeline: RAGPipeline,
    concurrencies: List[int],
) -> Dict[str, Any]:
    api = create_app(pipeline)
    transport = httpx.ASGITransport(app=api)

    results: Dict[str, Any] = {"validation_checks": {}, "load_tests": []}

    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        # 1. Health & validation checks (HTTP 422)
        h_resp = await client.get("/health")
        r_empty = await client.post("/query", json={"query": "   "})
        r_bad_mode = await client.post("/query", json={"query": "HbA1c?", "mode": "invalid_mode"})
        r_bad_k = await client.post("/query", json={"query": "HbA1c?", "top_k": 999})

        results["validation_checks"] = {
            "health_status": h_resp.status_code,
            "health_indexed_chunks": h_resp.json().get("indexed_chunks"),
            "empty_query_status": r_empty.status_code,
            "invalid_mode_status": r_bad_mode.status_code,
            "out_of_bounds_topk_status": r_bad_k.status_code,
            "all_passed": (
                h_resp.status_code == 200
                and r_empty.status_code == 422
                and r_bad_mode.status_code == 422
                and r_bad_k.status_code == 422
            ),
        }

        # Warm the cache with the 4 core questions so concurrent load tests
        # mirror steady-state production traffic (exact + semantic cache hits)
        # without bursting Groq free-tier TPM limits synchronously.
        for q in BENCHMARK_QUERIES[:4]:
            await client.post("/query", json={"query": q, "use_cache": True})
            time.sleep(1.5)

        # 2. Concurrent load tests (5 and 10 concurrent requests)
        for conc in concurrencies:
            batch_queries = [
                BENCHMARK_QUERIES[4 + (i % 8)]
                for i in range(conc)
            ]

            async def _send_one(q_text: str) -> Dict[str, Any]:
                t0 = time.perf_counter()
                resp = await client.post("/query", json={"query": q_text, "use_cache": True})
                elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
                if resp.status_code != 200:
                    return {"ok": False, "status": resp.status_code, "elapsed_ms": elapsed_ms, "cache_hit": False}
                data = resp.json()
                return {
                    "ok": True,
                    "status": 200,
                    "elapsed_ms": elapsed_ms,
                    "cache_hit": bool(data.get("cache_hit", False)),
                }

            t_wall0 = time.perf_counter()
            outcomes = await asyncio.gather(*[_send_one(q) for q in batch_queries])
            wall_ms = round((time.perf_counter() - t_wall0) * 1000.0, 2)

            latencies = [o["elapsed_ms"] for o in outcomes]
            ok_count = sum(1 for o in outcomes if o["ok"])
            hit_count = sum(1 for o in outcomes if o["cache_hit"])
            err_count = len(outcomes) - ok_count
            rps = round(len(outcomes) / max(wall_ms / 1000.0, 1e-6), 2)

            results["load_tests"].append({
                "concurrency": conc,
                "total_requests": len(outcomes),
                "wall_time_ms": wall_ms,
                "throughput_rps": rps,
                "avg_latency_ms": round(sum(latencies) / len(latencies), 2),
                "p95_latency_ms": _percentile(latencies, 95),
                "cache_hits": hit_count,
                "cache_hit_rate_pct": round((hit_count / len(outcomes)) * 100.0, 1),
                "error_count": err_count,
                "error_rate_pct": round((err_count / len(outcomes)) * 100.0, 1),
            })

    return results


def main():
    api_key = os.getenv("GROQ_API_KEY", "")
    if not api_key:
        raise RuntimeError("GROQ_API_KEY is required in .env to run benchmark_day7.py")

    corpus_path = os.path.join(ROOT_DIR, "data", "synthetic_medical_reports.md")
    log_path = os.path.join(ROOT_DIR, "logs", "rag_events.jsonl")
    if os.path.exists(log_path):
        os.remove(log_path)

    print("=" * 92)
    print("DAY 7 PRODUCTION-READY RAG BENCHMARK SUITE")
    print("=" * 92, flush=True)

    with tempfile.TemporaryDirectory() as tmpdir:
        store = FAISSVectorStore(persist_directory=os.path.join(tmpdir, "vs"))
        llm = GroqLLM(api_key=api_key, model="qwen/qwen3.8-27b", temperature=0.1, max_tokens=192)
        reranker = CrossEncoderReranker()
        obs_logger = RAGObservabilityLogger(log_path=log_path)

        cfg = RetrievalConfig(
            mode="hybrid_rrf_rerank",
            dense_top_k=10,
            bm25_top_k=10,
            final_top_k=3,
            rerank_top_k=3,
            rrf_k=60,
            rerank_enabled=True,
        )

        pipeline = RAGPipeline(
            vector_store=store,
            llm=llm,
            chunking_strategy="contextual",
            reranker=reranker,
            retrieval_config=cfg,
            logger=obs_logger,
        )

        # Warm up embeddings & cross-encoder
        chunks = pipeline.ingest(corpus_path, chunking_strategy="contextual", reset_index=True, batch_size=32)
        _ = reranker.rerank("warm up", chunks[:2], top_k=1)
        fp = pipeline.get_corpus_fingerprint(chunking_strategy="contextual", config=cfg)
        print(f"[OK] Indexed {len(chunks)} chunks | Corpus Fingerprint: {fp}\n", flush=True)

        # ── 1. Semantic Cache Safety Guardrail Checks ─────────────────────────
        print("-" * 92)
        print("1. SEMANTIC CACHE ISOLATION & INVALIDATION GUARDRAILS")
        print("-" * 92, flush=True)
        guard_cache = SemanticCache(embed_fn=store._embed, similarity_threshold=0.90)
        guard_cache.set(
            "What is SYN-001's HbA1c?",
            answer="SYN-001's HbA1c is 6.0%.",
            corpus_fingerprint=fp,
        )
        paraphrase_hit = guard_cache.get("What is SYN-001's HbA1c level?", corpus_fingerprint=fp)
        cross_patient_002 = guard_cache.get("What is SYN-002's HbA1c?", corpus_fingerprint=fp)
        cross_patient_003 = guard_cache.get("What is SYN-003's HbA1c?", corpus_fingerprint=fp)
        stale_fp_hit = guard_cache.get("What is SYN-001's HbA1c?", corpus_fingerprint="mutated_fingerprint_999")

        guardrails = {
            "paraphrase_same_patient_hit": paraphrase_hit is not None,
            "paraphrase_similarity": paraphrase_hit.get("cache_similarity") if paraphrase_hit else None,
            "cross_patient_syn002_blocked": cross_patient_002 is None,
            "cross_patient_syn003_blocked": cross_patient_003 is None,
            "stale_corpus_fingerprint_blocked": stale_fp_hit is None,
        }
        guardrails["all_passed"] = (
            guardrails["paraphrase_same_patient_hit"]
            and guardrails["cross_patient_syn002_blocked"]
            and guardrails["cross_patient_syn003_blocked"]
            and guardrails["stale_corpus_fingerprint_blocked"]
        )
        print(json.dumps(guardrails, indent=2), flush=True)

        # ── 2. Batch Document Ingestion Throughput + Corrupted File Resilience ──
        print("\n" + "-" * 92)
        print("2. BATCH DOCUMENT INGESTION BENCHMARK (Concurrent Parse + Batch-32 Embed)")
        print("-" * 92, flush=True)
        batch_dir = os.path.join(tmpdir, "batch_docs")
        os.makedirs(batch_dir, exist_ok=True)
        shutil.copy(corpus_path, os.path.join(batch_dir, "report_batch_1.md"))
        shutil.copy(corpus_path, os.path.join(batch_dir, "report_batch_2.md"))
        shutil.copy(corpus_path, os.path.join(batch_dir, "report_batch_3.md"))
        corrupted_pdf = os.path.join(batch_dir, "corrupted_scan.pdf")
        with open(corrupted_pdf, "wb") as f:
            f.write(b"%PDF-1.4\n\x00\xffCORRUPTED_BINARY_STREAM_WITHOUT_EOF")

        batch_store = FAISSVectorStore(persist_directory=os.path.join(tmpdir, "batch_vs"))
        batch_store._model = store._model
        batch_pipeline = RAGPipeline(
            vector_store=batch_store,
            llm=None,
            chunking_strategy="fixed",
            reranker=reranker,
        )
        bp = BatchDocumentProcessor(batch_size=32, max_workers=4)
        batch_report = bp.ingest_paths(
            batch_pipeline,
            paths=[batch_dir],
            chunking_strategy="fixed",
            reset_index=True,
            persist=False,
        )
        print(
            f"Files Processed: {batch_report['files_processed']} | "
            f"Files Failed (gracefully skipped): {len(batch_report['files_failed'])} | "
            f"Total Chunks: {batch_report['total_chunks']} | "
            f"Speed: {batch_report['docs_per_sec']} docs/s, {batch_report['chunks_per_sec']} chunks/s | "
            f"Total: {batch_report['total_ms']} ms",
            flush=True,
        )

        # ── 3. Cache Mode Comparison (15 Clinical Queries) ────────────────────
        print("\n" + "-" * 92)
        print("3. CACHE COMPARISON (12 Queries: 4 Unique + 4 Exact + 4 Paraphrases)")
        print("-" * 92, flush=True)
        no_cache_res = run_cache_suite(
            "No Cache",
            pipeline=pipeline,
            cfg=cfg,
            use_cache=False,
            queries=BENCHMARK_QUERIES,
        )

        print("  [Cooldown 55s to reset Groq TPM budget for fair Exact-Match comparison...]", flush=True)
        time.sleep(55.0)

        pipeline.cache = ExactMatchCache(ttl_seconds=3600.0, max_size=256)
        exact_cache_res = run_cache_suite(
            "Exact-Match Cache",
            pipeline=pipeline,
            cfg=cfg,
            use_cache=True,
            queries=BENCHMARK_QUERIES,
        )

        print("  [Cooldown 55s to reset Groq TPM budget for fair Semantic Cache comparison...]", flush=True)
        time.sleep(55.0)

        pipeline.cache = SemanticCache(embed_fn=store._embed, similarity_threshold=0.90, ttl_seconds=3600.0, max_size=256)
        semantic_cache_res = run_cache_suite(
            "Semantic Cache (0.90)",
            pipeline=pipeline,
            cfg=cfg,
            use_cache=True,
            queries=BENCHMARK_QUERIES,
        )

        cache_comparison = [no_cache_res, exact_cache_res, semantic_cache_res]
        print("| Mode | Avg Latency (ms) | P50 Latency (ms) | P95 Latency (ms) | Cache Hit Rate | Error Rate |")
        print("| :--- | :---: | :---: | :---: | :---: | :---: |")
        for row in cache_comparison:
            print(
                f"| {row['mode']} | {row['avg_latency_ms']:.2f} | {row['p50_latency_ms']:.2f} | "
                f"{row['p95_latency_ms']:.2f} | {row['cache_hit_rate_pct']:.1f}% | {row['error_rate_pct']:.1f}% |"
            )

        # ── 4. Concurrent Async FastAPI Load Test ─────────────────────────────
        print("\n" + "-" * 92)
        print("4. CONCURRENT ASYNC FASTAPI LOAD TEST (5 & 10 Concurrent Requests)")
        print("-" * 92, flush=True)
        pipeline.cache.clear()
        async_results = asyncio.run(run_async_tests(pipeline, concurrencies=[5, 10]))
        print(f"API Validation & Health Checks Passed: {async_results['validation_checks']['all_passed']}")
        print("| Concurrency | Throughput (req/s) | Avg Latency (ms) | P95 Latency (ms) | Cache Hit Rate | Error Rate |")
        print("| :---: | :---: | :---: | :---: | :---: | :---: |")
        for lt in async_results["load_tests"]:
            print(
                f"| {lt['concurrency']} | {lt['throughput_rps']:.2f} | {lt['avg_latency_ms']:.2f} | "
                f"{lt['p95_latency_ms']:.2f} | {lt['cache_hit_rate_pct']:.1f}% | {lt['error_rate_pct']:.1f}% |"
            )

        # ── 5. PHI-Safe Observability Audit ──────────────────────────────────
        with open(log_path, "r", encoding="utf-8") as f:
            log_text = f.read()
        log_lines = [json.loads(line) for line in log_text.strip().splitlines() if line.strip()]
        raw_query_leaked = any(
            marker in log_text
            for marker in ("SYN-001", "SYN-002", "SYN-003", "HbA1c", "troponin", api_key)
        )
        phi_audit = {
            "log_file": "logs/rag_events.jsonl",
            "events_logged": len(log_lines),
            "raw_phi_or_key_leaked": raw_query_leaked,
            "obs_summary": obs_logger.get_summary(),
        }
        print(
            f"\n[PHI Audit] Events Logged: {phi_audit['events_logged']} | "
            f"Raw Query/PHI/Key Leaked: {phi_audit['raw_phi_or_key_leaked']} | "
            f"Rolling P95: {phi_audit['obs_summary']['p95_total_ms']} ms",
            flush=True,
        )

        # Save JSON output
        out_path = os.path.join(ROOT_DIR, "scratch", "benchmark_day7_results.json")
        os.makedirs(os.path.dirname(out_path), exist_ok=True)
        summary_payload = {
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
            "corpus": os.path.basename(corpus_path),
            "indexed_chunks": len(chunks),
            "corpus_fingerprint": fp,
            "guardrails": guardrails,
            "batch_ingestion": batch_report,
            "cache_comparison": [
                {k: v for k, v in row.items() if k != "per_query"}
                for row in cache_comparison
            ],
            "cache_comparison_details": cache_comparison,
            "async_api": async_results,
            "phi_observability_audit": phi_audit,
        }
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(summary_payload, f, indent=2)
        print(f"\n[OK] Full Day 7 benchmark saved to: {out_path}", flush=True)


if __name__ == "__main__":
    main()
