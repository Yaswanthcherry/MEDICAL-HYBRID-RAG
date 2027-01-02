"""
Day 19 Benchmark — Production LLMOps & Observability (`benchmark_day19_medical_ops.py`).

Exercises `RequestTracer` (`logs/medical_llmops.jsonl`), `MetricsAggregator`,
FastAPI endpoints (`POST /query`, `GET /observability/metrics`, `GET /observability/traces`),
and Day 15 MCP tool event recording across:
  1. Single-patient & multi-patient parallel LangGraph queries
  2. Missing-evidence abstention (`short_circuit_abstention`)
  3. Semantic cache hit
  4. Offline LLM fallback / error-degraded mode (`deterministic_fallback`)
  5. Human-in-the-Loop (HITL) pause & resume
  6. Standard Hybrid + Reranker query path
  7. Day 15 MCP tool calls & FastAPI async endpoints
  8. Strict PHI-safety audit on every emitted JSONL line (zero raw clinical text / queries / keys)

Saves full telemetry & metrics snapshot to `scratch/benchmark_day19_medical_ops.json`.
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
from cache.semantic_cache import SemanticCache  # noqa: E402
from llm.groq_llm import GroqLLM  # noqa: E402
from monitoring.rag_logger import RAGObservabilityLogger  # noqa: E402
from observability.metrics import MetricsAggregator  # noqa: E402
from observability.tracer import RequestTracer  # noqa: E402
from rag.pipeline import RAGPipeline  # noqa: E402
from retrieval.reranker import CrossEncoderReranker  # noqa: E402
from retrieval.retrieval_config import RetrievalConfig  # noqa: E402
from services.async_rag import create_app  # noqa: E402
from vectorstore.faiss_store import FAISSVectorStore  # noqa: E402


PHI_LEAK_PROBES = [
    "Aarav Mehta",
    "Priya Nair",
    "Rohan Kulkarni",
    "Haemophilus influenzae",
    "Atorvastatin",
    "What is SYN-001's HbA1c?",
    "Compare SYN-001 and SYN-002",
    "gsk_",
]


async def _exercise_fastapi(pipeline: RAGPipeline) -> Dict[str, Any]:
    api = create_app(pipeline=pipeline)
    transport = httpx.ASGITransport(app=api)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        q_resp = await client.post(
            "/query",
            json={
                "query": "What is SYN-002's LVEF?",
                "multi_agent_rag": True,
                "parallel_graph": True,
                "use_cache": True,
                "thread_id": "day19_api_thread",
                "authorized_patient_ids": ["SYN-002"],
            },
        )
        m_resp = await client.get("/observability/metrics")
        t_resp = await client.get("/observability/traces?limit=20")

    return {
        "query_status": q_resp.status_code,
        "query_payload_keys": sorted(q_resp.json().keys()) if q_resp.status_code == 200 else [],
        "query_trace_id": q_resp.json().get("trace_id") if q_resp.status_code == 200 else None,
        "query_prompt_version": q_resp.json().get("prompt_version") if q_resp.status_code == 200 else None,
        "query_span_timings_ms": q_resp.json().get("span_timings_ms") if q_resp.status_code == 200 else {},
        "query_token_usage": q_resp.json().get("token_usage") if q_resp.status_code == 200 else {},
        "query_estimated_cost_usd": q_resp.json().get("estimated_cost_usd") if q_resp.status_code == 200 else 0.0,
        "metrics_status": m_resp.status_code,
        "metrics_payload": m_resp.json() if m_resp.status_code == 200 else {},
        "traces_status": t_resp.status_code,
        "traces_count": len(t_resp.json().get("traces", [])) if t_resp.status_code == 200 else 0,
    }


def _audit_jsonl(log_path: str, start_line: int) -> Dict[str, Any]:
    lines: List[str] = []
    if os.path.exists(log_path):
        with open(log_path, "r", encoding="utf-8") as fh:
            all_lines = [ln.strip() for ln in fh if ln.strip()]
        lines = all_lines[start_line:]

    parsed_ok = 0
    leaks_found: List[str] = []
    for ln in lines:
        try:
            json.loads(ln)
            parsed_ok += 1
        except Exception as exc:
            leaks_found.append(f"invalid_json:{exc}")
        low = ln.lower()
        for probe in PHI_LEAK_PROBES:
            if probe.lower() in low:
                leaks_found.append(probe)

    return {
        "log_path": log_path,
        "new_jsonl_lines": len(lines),
        "valid_json_lines": parsed_ok,
        "phi_or_key_leaks": leaks_found,
        "phi_safe": len(lines) > 0 and parsed_ok == len(lines) and len(leaks_found) == 0,
    }


def main() -> None:
    api_key = os.getenv("GROQ_API_KEY", "")
    corpus_path = os.path.join(ROOT_DIR, "data", "synthetic_medical_reports.md")
    log_path = os.path.join(ROOT_DIR, "logs", "medical_llmops.jsonl")
    out_path = os.path.join(ROOT_DIR, "scratch", "benchmark_day19_medical_ops.json")

    start_line = 0
    if os.path.exists(log_path):
        with open(log_path, "r", encoding="utf-8") as fh:
            start_line = sum(1 for ln in fh if ln.strip())

    print("=" * 108)
    print("DAY 19 BENCHMARK — PRODUCTION LLMOPS, TRACE SPANS, COST/TOKENS & PHI-SAFE OBSERVABILITY")
    print("=" * 108, flush=True)

    with tempfile.TemporaryDirectory() as tmpdir:
        store = FAISSVectorStore(persist_directory=tmpdir)
        llm = GroqLLM(api_key=api_key, model="llama-3.3-70b-versatile", temperature=0.1, max_tokens=1024) if api_key else None
        reranker = CrossEncoderReranker()
        cache = SemanticCache(embed_fn=store._embed, similarity_threshold=0.90)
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
        metrics = pipeline.metrics
        chunks = pipeline.ingest(corpus_path, chunking_strategy="contextual", reset_index=True)
        _ = reranker.rerank("warm up", chunks[:2], top_k=1)
        print(f"[OK] Indexed {len(chunks)} chunks | prompt_version={tracer.prompt_version}\n", flush=True)

        workload: List[Dict[str, Any]] = [
            {
                "label": "single_patient_hba1c",
                "query": "What is SYN-001's HbA1c?",
                "kwargs": {
                    "multi_agent_rag": True,
                    "parallel_graph": True,
                    "use_cache": True,
                    "thread_id": "day19_t1",
                    "authorized_patient_ids": ["SYN-001"],
                },
            },
            {
                "label": "single_patient_lvef",
                "query": "What is SYN-002's LVEF?",
                "kwargs": {
                    "multi_agent_rag": True,
                    "parallel_graph": True,
                    "use_cache": True,
                    "thread_id": "day19_t2",
                    "authorized_patient_ids": ["SYN-002"],
                },
            },
            {
                "label": "multi_patient_compare",
                "query": "Compare SYN-001 and SYN-002 findings.",
                "kwargs": {
                    "multi_agent_rag": True,
                    "parallel_graph": True,
                    "use_cache": False,
                    "thread_id": "day19_t3",
                    "authorized_patient_ids": ["SYN-001", "SYN-002"],
                },
            },
            {
                "label": "missing_evidence_abstain",
                "query": "What was SYN-002's coronary angiography result?",
                "kwargs": {
                    "multi_agent_rag": True,
                    "parallel_graph": True,
                    "use_cache": False,
                    "thread_id": "day19_t4",
                    "authorized_patient_ids": ["SYN-002"],
                },
            },
            {
                "label": "standard_hybrid_glucose",
                "query": "What was Patient SYN-001's fasting glucose level?",
                "kwargs": {
                    "multi_agent_rag": False,
                    "use_cache": True,
                },
            },
            {
                "label": "semantic_cache_hit",
                "query": "What is Patient SYN-001's fasting glucose level?",
                "kwargs": {
                    "multi_agent_rag": False,
                    "use_cache": True,
                },
            },
            {
                "label": "hitl_pause_lvef",
                "query": "What is SYN-002's LVEF?",
                "kwargs": {
                    "multi_agent_rag": True,
                    "parallel_graph": True,
                    "use_cache": False,
                    "require_human_review": True,
                    "thread_id": "day19_hitl",
                    "authorized_patient_ids": ["SYN-002"],
                },
            },
        ]

        per_case: List[Dict[str, Any]] = []
        for item in workload:
            res = pipeline.run_with_details(item["query"], **item["kwargs"])
            s_out = res.get("structured_output") or (res.get("trace") or {}).get("structured_output") or {}
            raw_lat = res.get("latency_ms", 0.0)
            lat_total = float(raw_lat.get("total_ms", 0.0)) if isinstance(raw_lat, dict) else float(raw_lat or 0.0)
            record = {
                "label": item["label"],
                "trace_id": res.get("trace_id"),
                "prompt_version": res.get("prompt_version"),
                "cache_hit": res.get("cache_hit", False),
                "approval_status": res.get("approval_status", "not_required"),
                "pending_review": res.get("pending_review", False),
                "parse_mode": s_out.get("parse_mode") if isinstance(s_out, dict) else None,
                "latency_ms": lat_total,
                "latency_breakdown": raw_lat if isinstance(raw_lat, dict) else {},
                "span_timings_ms": res.get("span_timings_ms", {}),
                "token_usage": res.get("token_usage", {}),
                "estimated_cost_usd": res.get("estimated_cost_usd", 0.0),
            }
            per_case.append(record)
            print(
                f"[{item['label']:<24}] lat={record['latency_ms']:>7.1f}ms | "
                f"tok={record['token_usage'].get('total_tokens', 0):>4} | "
                f"cost=${record['estimated_cost_usd']:.6f} | "
                f"parse={str(record['parse_mode']):<24} | spans={record['span_timings_ms']}",
                flush=True,
            )

        # Resume HITL thread cleanly to verify Day 12 intact alongside Day 19 tracing
        hitl_resumed = pipeline.resume_review(
            thread_id="day19_hitl",
            decision="approved",
            reviewer="Dr. QA",
            notes="Verified LVEF 58%",
        )

        # Offline LLM deterministic fallback case (simulated error/degraded LLM unavailability)
        saved_llm = pipeline.llm
        try:
            pipeline.llm = None
            fb_res = pipeline.run_with_details(
                "Which organism was isolated from SYN-003's sputum culture?",
                multi_agent_rag=True,
                parallel_graph=True,
                use_cache=False,
                thread_id="day19_fallback",
                authorized_patient_ids=["SYN-003"],
            )
            fb_s_out = fb_res.get("structured_output") or {}
            fb_raw_lat = fb_res.get("latency_ms", 0.0)
            fb_lat_total = float(fb_raw_lat.get("total_ms", 0.0)) if isinstance(fb_raw_lat, dict) else float(fb_raw_lat or 0.0)
            fb_record = {
                "label": "offline_deterministic_fallback",
                "trace_id": fb_res.get("trace_id"),
                "prompt_version": fb_res.get("prompt_version"),
                "cache_hit": False,
                "parse_mode": fb_s_out.get("parse_mode") if isinstance(fb_s_out, dict) else None,
                "latency_ms": fb_lat_total,
                "latency_breakdown": fb_raw_lat if isinstance(fb_raw_lat, dict) else {},
                "span_timings_ms": fb_res.get("span_timings_ms", {}),
                "token_usage": fb_res.get("token_usage", {}),
                "estimated_cost_usd": fb_res.get("estimated_cost_usd", 0.0),
            }
            per_case.append(fb_record)
            print(
                f"[{fb_record['label']:<24}] lat={fb_record['latency_ms']:>7.1f}ms | "
                f"tok={fb_record['token_usage'].get('total_tokens', 0):>4} | "
                f"cost=${fb_record['estimated_cost_usd']:.6f} | "
                f"parse={str(fb_record['parse_mode']):<24} | spans={fb_record['span_timings_ms']}",
                flush=True,
            )
        finally:
            pipeline.llm = saved_llm

        # Day 15 MCP tool event tracking verification
        t0 = time.perf_counter()
        mcp_ok_raw = get_report_test_results("SYN-001", authorized_patient_ids=["SYN-001"])
        mcp_ok = json.loads(mcp_ok_raw) if isinstance(mcp_ok_raw, str) else mcp_ok_raw
        pipeline.tracer.record_tool_event(
            tool_name="mcp:get_report_test_results",
            status=str(mcp_ok.get("status", "ok")),
            duration_ms=round((time.perf_counter() - t0) * 1000.0, 2),
        )

        t1 = time.perf_counter()
        mcp_acl_raw = get_report_test_results("SYN-002", authorized_patient_ids=["SYN-001"])
        mcp_acl = json.loads(mcp_acl_raw) if isinstance(mcp_acl_raw, str) else mcp_acl_raw
        pipeline.tracer.record_tool_event(
            tool_name="mcp:get_report_test_results",
            status=str(mcp_acl.get("status", "access_denied")),
            duration_ms=round((time.perf_counter() - t1) * 1000.0, 2),
            error_type="AccessDenied" if mcp_acl.get("status") == "access_denied" else None,
        )

        # FastAPI async endpoint check
        fastapi_check = asyncio.run(_exercise_fastapi(pipeline))
        summary = metrics.summarize()
        phi_audit = _audit_jsonl(log_path, start_line)

        payload = {
            "prompt_version": tracer.prompt_version,
            "hooks": tracer.hooks_status(),
            "hitl_resumed_status": hitl_resumed.get("approval_status"),
            "per_case": per_case,
            "metrics_summary": summary,
            "fastapi_check": fastapi_check,
            "phi_audit": phi_audit,
        }
        os.makedirs(os.path.dirname(out_path), exist_ok=True)
        with open(out_path, "w", encoding="utf-8") as fh:
            json.dump(payload, fh, indent=2)

        print("\n" + "-" * 108)
        print("METRICS SUMMARY:", json.dumps(summary, indent=2))
        print("FASTAPI CHECK:", json.dumps({k: v for k, v in fastapi_check.items() if k != "metrics_payload"}, indent=2))
        print("PHI AUDIT:", json.dumps(phi_audit, indent=2))
        print("-" * 108, flush=True)


if __name__ == "__main__":
    main()
