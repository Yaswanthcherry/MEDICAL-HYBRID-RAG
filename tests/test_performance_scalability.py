"""
Offline Tests for Day 24 Performance Optimization & Scalability.

Covers:
  1. ACL-scoped SemanticCache & RedisSemanticCache keys (0 cross-patient leaks on ID-less queries)
  2. Incremental chunk content-hash deduplication (0 re-embeds & cache preserved when unchanged)
  3. Stage P50/P95 breakdown (`retrieval`, `rerank`, `generation`) in `MetricsAggregator`
  4. Bounded `MAX_CONCURRENT_QUERIES` semaphore backpressure (HTTP 503 + Retry-After)
"""
from __future__ import annotations

import asyncio
import time

import httpx
import pytest

from cache.redis_cache import RedisSemanticCache
from ingestion.batch_processor import BatchDocumentProcessor
from observability.metrics import MetricsAggregator
from observability.tracer import RequestTracer
from rag.pipeline import RAGPipeline
from retrieval.retrieval_config import RetrievalConfig
from services.async_rag import create_app
from vectorstore.faiss_store import FAISSVectorStore
from tests.conftest import StubGroqLLM, deterministic_stub_embed


def test_acl_scoped_cache_prevents_idless_cross_patient_leak(tmp_path):
    cache = RedisSemanticCache(embed_fn=deterministic_stub_embed, redis_url="", similarity_threshold=0.90)
    idless_query = "Summarize recent abnormal laboratory biomarkers."

    cache.set(
        query=idless_query,
        answer="SYN-002 high-sensitivity troponin T is 4 ng/L and LVEF is 58%.",
        corpus_fingerprint="fp_v1",
        authorized_patient_ids=["SYN-001", "SYN-002"],
    )

    # Same ACL scope hits
    hit_same = cache.get(
        query=idless_query,
        corpus_fingerprint="fp_v1",
        authorized_patient_ids=["SYN-002", "SYN-001"],
    )
    assert hit_same is not None
    assert hit_same["cache_type"] == "exact"

    # Different restricted ACL scope MUST miss (even with identical normalized query & entities=())
    miss_other = cache.get(
        query=idless_query,
        corpus_fingerprint="fp_v1",
        authorized_patient_ids=["SYN-001"],
    )
    assert miss_other is None

    # Unrestricted scope (`None`) also stays isolated from restricted callers
    miss_global = cache.get(
        query=idless_query,
        corpus_fingerprint="fp_v1",
        authorized_patient_ids=None,
    )
    assert miss_global is None


def test_incremental_dedup_skips_unchanged_and_preserves_cache(
    tmp_path, synthetic_corpus_path: str, stub_reranker, stub_llm
):
    embed_calls = []

    def _counting_embed(texts, batch_size: int = 32):
        embed_calls.append(len(texts))
        return deterministic_stub_embed(texts, batch_size=batch_size)

    store = FAISSVectorStore(persist_directory=str(tmp_path / "inc_faiss"))
    store._embed = _counting_embed  # type: ignore[method-assign]
    cache = RedisSemanticCache(embed_fn=_counting_embed, redis_url="")
    pipeline = RAGPipeline(
        vector_store=store,
        llm=stub_llm,
        reranker=stub_reranker,
        chunking_strategy="fixed",
        retrieval_config=RetrievalConfig(mode="hybrid_rrf_rerank", rerank_enabled=True),
        cache=cache,
        tracer=RequestTracer(log_path=str(tmp_path / "inc_ops.jsonl")),
    )

    bp = BatchDocumentProcessor(batch_size=32, max_workers=2)
    r1 = bp.ingest_paths(pipeline, [synthetic_corpus_path], chunking_strategy="fixed", reset_index=True)
    initial_count = store.document_count
    assert initial_count > 0
    assert r1["chunks_added"] == initial_count
    assert r1["skipped_unchanged"] == 0

    # Warm semantic cache
    fp = pipeline.get_corpus_fingerprint(authorized_patient_ids=["SYN-001"])
    cache.set(
        query="What is SYN-001 HbA1c?",
        answer="SYN-001 HbA1c is 6.0%.",
        corpus_fingerprint=fp,
        authorized_patient_ids=["SYN-001"],
    )
    embeds_before_reingest = len(embed_calls)

    # Re-ingest identical corpus with reset_index=False -> zero new embeds, zero duplicates, cache preserved
    r2 = bp.ingest_paths(pipeline, [synthetic_corpus_path], chunking_strategy="fixed", reset_index=False)
    assert r2["chunks_added"] == 0
    assert r2["skipped_unchanged"] == initial_count
    assert store.document_count == initial_count
    assert len(embed_calls) == embeds_before_reingest
    assert cache.get("What is SYN-001 HbA1c?", corpus_fingerprint=fp, authorized_patient_ids=["SYN-001"]) is not None

    # Adding 1 net-new chunk embeds ONLY 1 chunk and invalidates stale cache
    added = pipeline.ingest_chunks(
        [{"document_id": "SYN-999", "section": "Follow-up", "text": "SYN-999 follow-up note added.", "source": "new.md"}],
        reset_index=False,
    )
    assert len(added) == 1
    assert pipeline.last_ingest_stats["chunks_added"] == 1
    assert store.document_count == initial_count + 1
    assert cache.get("What is SYN-001 HbA1c?", corpus_fingerprint=fp, authorized_patient_ids=["SYN-001"]) is None


@pytest.mark.asyncio
async def test_stage_latency_percentiles_and_query_backpressure(
    tmp_path, synthetic_corpus_path: str, stub_reranker
):
    def _slow_gen(prompt: str) -> str:
        time.sleep(0.25)
        return StubGroqLLM._default_response(prompt)

    slow_llm = StubGroqLLM(custom_fn=_slow_gen)
    store = FAISSVectorStore(persist_directory=str(tmp_path / "bp_faiss"))
    store._embed = deterministic_stub_embed  # type: ignore[method-assign]
    tracer = RequestTracer(log_path=str(tmp_path / "bp_ops.jsonl"))
    pipeline = RAGPipeline(
        vector_store=store,
        llm=slow_llm,
        reranker=stub_reranker,
        chunking_strategy="fixed",
        retrieval_config=RetrievalConfig(mode="hybrid_rrf_rerank", rerank_enabled=True),
        cache=RedisSemanticCache(embed_fn=deterministic_stub_embed, redis_url=""),
        tracer=tracer,
    )
    pipeline.ingest(synthetic_corpus_path, chunking_strategy="fixed", reset_index=True)

    api = create_app(
        pipeline=pipeline,
        api_keys=["bp-key"],
        require_auth=True,
        rate_limit_rpm=100,
        max_concurrent_queries=1,
        query_queue_timeout_s=0.05,
    )
    async with api.router.lifespan_context(api):
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=api),
            base_url="http://test",
        ) as client:
            hdrs = {"X-API-Key": "bp-key"}
            resps = await asyncio.gather(
                client.post("/query", headers=hdrs, json={"query": "What is SYN-001's HbA1c?", "use_cache": False}),
                client.post("/query", headers=hdrs, json={"query": "What is SYN-002's LVEF?", "use_cache": False}),
                client.post("/query", headers=hdrs, json={"query": "What is SYN-003's sputum culture?", "use_cache": False}),
            )
            statuses = [r.status_code for r in resps]
            assert 200 in statuses
            assert 503 in statuses
            busy_resp = next(r for r in resps if r.status_code == 503)
            assert busy_resp.headers.get("retry-after") == "1"

            m_resp = await client.get("/observability/metrics", headers=hdrs)
            assert m_resp.status_code == 200
            stage_lat = m_resp.json()["stage_latency_ms"]
            for stage_name in ("retrieval", "rerank", "generation"):
                assert set(stage_lat[stage_name].keys()) == {"avg", "p50", "p95"}

    # Verify standalone MetricsAggregator matches
    agg = MetricsAggregator(tracer).summarize()
    assert agg["stage_latency_ms"]["generation"]["p95"] >= 0.0
