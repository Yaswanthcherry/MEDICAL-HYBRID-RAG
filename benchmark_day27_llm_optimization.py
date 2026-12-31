"""
Day 27 Offline Advanced LLM Engineering & Inference Optimization Benchmark:
Tests offline with deterministic stubs:
  1. Task-tier inference profiles (`fast` rewrite vs `synthesis` response) + KV system/user split
  2. Transient 429/timeout fallback model rotation
  3. Zero-retry ACL short-circuit in structured repair loop
  4. SSE `/query/stream` TTFT, TPS, cost & `MetricsAggregator` `streaming_metrics`
  5. ACL-scoped cache isolation preserved under streaming & tiered inference

Saves structured output to scratch/benchmark_day27_llm_optimization.json.
"""
from __future__ import annotations

import json
import os
import sys
import tempfile
import time
from types import SimpleNamespace

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("TQDM_DISABLE", "1")

_ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
_APP_DIR = os.path.join(_ROOT_DIR, "app")
if _APP_DIR not in sys.path:
    sys.path.insert(0, _APP_DIR)
if _ROOT_DIR not in sys.path:
    sys.path.insert(0, _ROOT_DIR)

from fastapi.testclient import TestClient  # noqa: E402

from cache.redis_cache import RedisSemanticCache  # noqa: E402
from llm.groq_llm import GroqLLM, inference_profile_for_tier  # noqa: E402
from monitoring.rag_logger import RAGObservabilityLogger  # noqa: E402
from observability.tracer import RequestTracer  # noqa: E402
from orchestration.structured_output import parse_and_validate_clinical_output  # noqa: E402
from rag.pipeline import RAGPipeline  # noqa: E402
from rag.prompt import SYSTEM_PROMPT, build_messages  # noqa: E402
from retrieval.reranker import CrossEncoderReranker  # noqa: E402
from retrieval.retrieval_config import RetrievalConfig  # noqa: E402
from services.async_rag import create_app  # noqa: E402
from tests.conftest import (  # noqa: E402
    StubCrossEncoderModel,
    StubGroqLLM,
    deterministic_stub_embed,
)
from vectorstore.faiss_store import FAISSVectorStore  # noqa: E402


class _BenchmarkFakeCompletions:
    def __init__(self):
        self.calls = []

    def create(self, **kwargs):
        self.calls.append(kwargs)
        if len(self.calls) == 1 and kwargs.get("model") == "qwen/qwen3.8-27b":
            raise RuntimeError("HTTP 429 rate limit exceeded")
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content="SYN-001 HbA1c is 6.0%."))],
            usage=SimpleNamespace(prompt_tokens=64, completion_tokens=16, total_tokens=80),
        )


def _build_offline_pipeline(tmp_dir: str) -> RAGPipeline:
    store = FAISSVectorStore(persist_directory=os.path.join(tmp_dir, "faiss"))
    store._embed = deterministic_stub_embed  # type: ignore[method-assign]
    pipeline = RAGPipeline(
        vector_store=store,
        llm=StubGroqLLM(),
        reranker=CrossEncoderReranker(model=StubCrossEncoderModel()),
        chunking_strategy="fixed",
        retrieval_config=RetrievalConfig(
            mode="hybrid_rrf_rerank",
            dense_top_k=10,
            bm25_top_k=10,
            final_top_k=5,
            rerank_top_k=5,
            rrf_k=60,
            rerank_enabled=True,
        ),
        cache=RedisSemanticCache(embed_fn=deterministic_stub_embed, redis_url=""),
        logger=RAGObservabilityLogger(log_path=os.path.join(tmp_dir, "logs", "rag_events.jsonl")),
        tracer=RequestTracer(log_path=os.path.join(tmp_dir, "logs", "medical_llmops.jsonl")),
    )
    corpus_path = os.path.join(_ROOT_DIR, "data", "synthetic_medical_reports.md")
    pipeline.ingest(corpus_path, chunking_strategy="fixed", reset_index=True)
    return pipeline


def main() -> int:
    t0_all = time.perf_counter()
    checks = []

    # 1. InferenceConfig tiers & KV system/user split
    t0 = time.perf_counter()
    fast_cfg = inference_profile_for_tier("fast", seed=42)
    synth_cfg = inference_profile_for_tier("synthesis", system_prompt=SYSTEM_PROMPT, seed=42)
    sys_p, usr_p = build_messages(
        "What is SYN-001's HbA1c?",
        [{"document_id": "SYN-001", "section": "Labs", "text": "HbA1c: 6.0%"}],
    )
    checks.append({
        "check": "tier_profiles_and_kv_split",
        "passed": (
            fast_cfg.temperature == 0.0
            and fast_cfg.max_tokens == 256
            and synth_cfg.temperature == 0.1
            and sys_p == SYSTEM_PROMPT
            and SYSTEM_PROMPT not in usr_p
        ),
        "fast_max_tokens": fast_cfg.max_tokens,
        "synth_temperature": synth_cfg.temperature,
        "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
    })

    # 2. Transient 429 fallback rotation
    t0 = time.perf_counter()
    groq = GroqLLM(api_key="offline-key", model="qwen/qwen3.8-27b")
    comp = _BenchmarkFakeCompletions()
    groq._client = SimpleNamespace(chat=SimpleNamespace(completions=comp))
    ans = groq.generate(usr_p, inference_config=synth_cfg)
    checks.append({
        "check": "transient_429_model_fallback",
        "passed": (
            "6.0%" in ans
            and len(comp.calls) == 2
            and comp.calls[0]["messages"][0]["role"] == "system"
            and groq.last_fallback_used is True
            and groq.model == "qwen/qwen3.8-27b"
        ),
        "attempts": len(comp.calls),
        "fallback_model_used": groq.last_model_used,
        "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
    })

    # 3. Zero-retry ACL short-circuit in structured repair
    t0 = time.perf_counter()
    rep_calls = {"n": 0}
    acl_res = parse_and_validate_clinical_output(
        json.dumps({
            "status": "ok",
            "patient_ids": ["SYN-002"],
            "summary": "Unauthorized SYN-002 summary.",
            "findings": [],
            "citations": [],
            "missing_evidence": [],
            "conflicts": [],
            "confidence": 0.9,
            "requires_human_review": False,
        }),
        expected_patient_ids=["SYN-001"],
        authorized_patient_ids=["SYN-001"],
        retrieved_documents=[{"document_id": "SYN-001", "section": "Labs", "text": "HbA1c: 6.0%"}],
        llm_repair_fn=lambda _b, _e: (rep_calls.__setitem__("n", rep_calls["n"] + 1), "{}")[1],
        max_retries=2,
    )
    checks.append({
        "check": "acl_repair_skip_zero_wasted_calls",
        "passed": rep_calls["n"] == 0 and acl_res["used_fallback"] is True,
        "repair_llm_calls": rep_calls["n"],
        "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
    })

    # 4 & 5. SSE /query/stream TTFT/TPS telemetry & ACL cache isolation
    with tempfile.TemporaryDirectory() as tmp_dir:
        pipeline = _build_offline_pipeline(tmp_dir)
        app = create_app(pipeline=pipeline)
        with TestClient(app) as client:
            t0 = time.perf_counter()
            with client.stream(
                "POST",
                "/query/stream",
                json={
                    "query": "What is SYN-001's HbA1c?",
                    "authorized_patient_ids": ["SYN-001"],
                    "inference_tier": "synthesis",
                    "use_cache": True,
                },
            ) as s1:
                raw1 = s1.read().decode("utf-8")
            done1 = json.loads(
                [ln for ln in raw1.splitlines() if ln.startswith("data:")][-1]
                .replace("data:", "", 1)
                .strip()
            )
            checks.append({
                "check": "sse_streaming_ttft_and_tps",
                "passed": (
                    s1.status_code == 200
                    and "event: token" in raw1
                    and "6.0%" in raw1
                    and done1["ttft_ms"] >= 0.0
                    and done1["tokens_per_sec"] >= 0.0
                ),
                "ttft_ms": done1["ttft_ms"],
                "tokens_per_sec": done1["tokens_per_sec"],
                "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            })

            # ID-less query cached under SYN-001 must NOT leak to SYN-002 caller
            t0 = time.perf_counter()
            r_syn1 = client.post(
                "/query",
                json={"query": "What is the cholesterol value?", "authorized_patient_ids": ["SYN-001"], "use_cache": True},
            )
            r_syn2 = client.post(
                "/query",
                json={"query": "What is the cholesterol value?", "authorized_patient_ids": ["SYN-002"], "use_cache": True},
            )
            m_sum = client.get("/observability/metrics").json()
            checks.append({
                "check": "acl_cache_isolation_and_streaming_metrics",
                "passed": (
                    r_syn1.status_code == 200
                    and r_syn2.status_code == 200
                    and r_syn2.json()["cache_hit"] is False
                    and m_sum["streaming_metrics"]["streamed_requests"] >= 1
                ),
                "syn2_cache_hit_on_syn1_entry": r_syn2.json()["cache_hit"],
                "streamed_requests": m_sum["streaming_metrics"]["streamed_requests"],
                "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            })

    passed = sum(1 for c in checks if c["passed"])
    summary = {
        "day": 27,
        "topic": "Advanced LLM Engineering & Inference Optimization",
        "offline_mode": True,
        "checks_passed": passed,
        "checks_total": len(checks),
        "pass_rate_pct": round(100.0 * passed / len(checks), 1),
        "total_duration_ms": round((time.perf_counter() - t0_all) * 1000.0, 2),
        "results": checks,
    }

    out_path = os.path.join(_ROOT_DIR, "scratch", "benchmark_day27_llm_optimization.json")
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print(json.dumps(summary, indent=2))
    return 0 if passed == len(checks) else 1


if __name__ == "__main__":
    raise SystemExit(main())
