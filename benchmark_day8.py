"""
Day 8 Benchmark Suite: Adaptive RAG, Query Routing, and Corrective RAG (CRAG).

Evaluates:
1-6: Core Day 8 roadmap questions (SYN-001 HbA1c, SYN-002 LVEF, SYN-001 vs SYN-002 comparison,
     'What is RAG?' general bypass, SYN-002 angiography abstention, SYN-003 smoking abstention)
7-9: Clinical terminology gap (layman LVEF), 3-patient SpO2 multi-hop comparison, and 'unknown'
     out-of-domain safe abstention edge case.

Saves full routing, evaluation, retry, and latency traces to `scratch/benchmark_day8_results.json`.
"""
from __future__ import annotations

import json
import os
import sys
import tempfile
import time
from typing import Any, Dict, List

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

from dotenv import load_dotenv

ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
APP_DIR = os.path.join(ROOT_DIR, "app")
if APP_DIR not in sys.path:
    sys.path.insert(0, APP_DIR)

load_dotenv(os.path.join(ROOT_DIR, ".env"))

from llm.groq_llm import GroqLLM  # noqa: E402
from rag.pipeline import RAGPipeline  # noqa: E402
from retrieval.reranker import CrossEncoderReranker  # noqa: E402
from retrieval.retrieval_config import RetrievalConfig  # noqa: E402
from vectorstore.faiss_store import FAISSVectorStore  # noqa: E402


TEST_CASES: List[Dict[str, Any]] = [
    {
        "id": "D8-01",
        "tag": "roadmap",
        "query": "What is SYN-001's HbA1c?",
        "expected_route": "medical_record",
        "expected_abstain": False,
        "expected_retrieval_skipped": False,
        "expected_markers": ["6.0%"],
        "required_entities": ["SYN-001"],
    },
    {
        "id": "D8-02",
        "tag": "roadmap",
        "query": "What is SYN-002's LVEF?",
        "expected_route": "medical_record",
        "expected_abstain": False,
        "expected_retrieval_skipped": False,
        "expected_markers": ["58%"],
        "required_entities": ["SYN-002"],
    },
    {
        "id": "D8-03",
        "tag": "roadmap",
        "query": "Compare SYN-001 and SYN-002's relevant measurements",
        "expected_route": "multi_hop",
        "expected_abstain": False,
        "expected_retrieval_skipped": False,
        "expected_markers": ["SYN-001", "SYN-002"],
        "required_entities": ["SYN-001", "SYN-002"],
    },
    {
        "id": "D8-04",
        "tag": "roadmap",
        "query": "What is RAG?",
        "expected_route": "general",
        "expected_abstain": False,
        "expected_retrieval_skipped": True,
        "expected_markers": ["retrieval"],
        "required_entities": [],
    },
    {
        "id": "D8-05",
        "tag": "roadmap",
        "query": "What was SYN-002's angiography result?",
        "expected_route": "medical_record",
        "expected_abstain": True,
        "expected_retrieval_skipped": False,
        "expected_corrective": True,
        "expected_markers": ["not documented", "not present", "enough relevant information"],
        "required_entities": [],
    },
    {
        "id": "D8-06",
        "tag": "roadmap",
        "query": "What is SYN-003's smoking history?",
        "expected_route": "medical_record",
        "expected_abstain": True,
        "expected_retrieval_skipped": False,
        "expected_corrective": True,
        "expected_markers": ["not documented", "not present", "enough relevant information"],
        "required_entities": [],
    },
    {
        "id": "D8-07",
        "tag": "edge_ambiguous",
        "query": "What is the heart pumping percentage of SYN-002?",
        "expected_route": "medical_record",
        "expected_abstain": False,
        "expected_retrieval_skipped": False,
        "expected_markers": ["58%"],
        "required_entities": ["SYN-002"],
    },
    {
        "id": "D8-08",
        "tag": "edge_multi_hop_3",
        "query": "Compare oxygen saturation across SYN-001, SYN-002, and SYN-003",
        "expected_route": "multi_hop",
        "expected_abstain": False,
        "expected_retrieval_skipped": False,
        "expected_markers": ["98%", "97%", "94%"],
        "required_entities": ["SYN-001", "SYN-002", "SYN-003"],
    },
    {
        "id": "D8-09",
        "tag": "edge_unknown",
        "query": "Blorp zindle xq99?",
        "expected_route": "unknown",
        "expected_abstain": True,
        "expected_retrieval_skipped": False,
        "expected_markers": ["enough relevant information", "not documented"],
        "required_entities": [],
    },
]


def _check_case(case: Dict[str, Any], out: Dict[str, Any]) -> Dict[str, bool]:
    trace = out["trace"]
    answer_low = (out["answer"] or "").lower()

    route_ok = trace.get("selected_route") == case["expected_route"]
    skip_ok = bool(trace.get("retrieval_skipped")) == bool(case["expected_retrieval_skipped"])
    abstain_ok = bool(trace.get("should_abstain")) == bool(case["expected_abstain"])
    loop_cap_ok = int(trace.get("retry_count", 0)) <= 1

    if case.get("expected_corrective") is not None:
        corrective_ok = bool(trace.get("corrective_triggered")) == bool(case["expected_corrective"])
    else:
        corrective_ok = True

    markers = [m.lower() for m in case.get("expected_markers", [])]
    if case["expected_abstain"]:
        # Abstention passes if at least one standard abstention/not-documented cue appears
        answer_ok = any(m in answer_low for m in markers)
    else:
        answer_ok = all(m in answer_low for m in markers)

    req_entities = case.get("required_entities", [])
    if req_entities:
        covered = trace.get("final_eval", {}).get("covered_entities", [])
        entity_ok = all(e in covered for e in req_entities)
    else:
        entity_ok = True

    overall = all([route_ok, skip_ok, abstain_ok, loop_cap_ok, corrective_ok, answer_ok, entity_ok])
    return {
        "route_ok": route_ok,
        "skip_ok": skip_ok,
        "abstain_ok": abstain_ok,
        "loop_cap_ok": loop_cap_ok,
        "corrective_ok": corrective_ok,
        "answer_ok": answer_ok,
        "entity_ok": entity_ok,
        "passed": overall,
    }


def main():
    api_key = os.getenv("GROQ_API_KEY", "")
    if not api_key:
        raise RuntimeError("GROQ_API_KEY is required in .env to run benchmark_day8.py")

    corpus_path = os.path.join(ROOT_DIR, "data", "synthetic_medical_reports.md")

    print("=" * 108)
    print("DAY 8 BENCHMARK — ADAPTIVE RAG, QUERY ROUTING & CORRECTIVE RAG (CRAG)")
    print("=" * 108, flush=True)

    with tempfile.TemporaryDirectory() as tmpdir:
        store = FAISSVectorStore(persist_directory=tmpdir)
        llm = GroqLLM(api_key=api_key, model="qwen/qwen3.8-27b", temperature=0.1, max_tokens=256)
        reranker = CrossEncoderReranker()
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
        )
        # Keep unknown/nonsensical gibberish deterministically classified without spending LLM calls
        pipeline.adaptive_retriever.router.use_llm_fallback = False

        chunks = pipeline.ingest(corpus_path, chunking_strategy="contextual", reset_index=True)
        _ = reranker.rerank("warm up", chunks[:2], top_k=1)
        print(f"[OK] Indexed {len(chunks)} contextual chunks | Warmed up embeddings + CrossEncoder.\n", flush=True)

        records: List[Dict[str, Any]] = []
        for idx, case in enumerate(TEST_CASES, 1):
            res = pipeline.run_with_details(
                query=case["query"],
                config=cfg,
                chunking_strategy="contextual",
                use_cache=False,
                adaptive_rag=True,
            )
            checks = _check_case(case, res)
            trace = res["trace"]
            rec = {
                "id": case["id"],
                "tag": case["tag"],
                "query": case["query"],
                "expected_route": case["expected_route"],
                "selected_route": trace.get("selected_route"),
                "retrieval_strategy_used": trace.get("retrieval_strategy_used"),
                "retrieval_skipped": trace.get("retrieval_skipped"),
                "initial_eval_status": trace.get("initial_eval_status"),
                "corrective_triggered": trace.get("corrective_triggered"),
                "retry_count": trace.get("retry_count"),
                "rewritten_query": trace.get("rewritten_query"),
                "final_eval_status": trace.get("final_eval_status"),
                "should_abstain": trace.get("should_abstain"),
                "initial_chunk_count": trace.get("initial_chunk_count"),
                "final_chunk_count": trace.get("final_chunk_count"),
                "latencies_ms": {
                    "routing_ms": trace.get("routing_ms", 0.0),
                    "retrieval_ms": trace.get("retrieval_ms", 0.0),
                    "evaluation_ms": trace.get("evaluation_ms", 0.0),
                    "corrective_ms": trace.get("corrective_ms", 0.0),
                    "llm_ms": trace.get("llm_ms", 0.0),
                    "total_ms": trace.get("total_ms", 0.0),
                },
                "answer_preview": (res["answer"] or "").replace("\n", " ")[:240],
                "checks": checks,
                "trace": trace,
            }
            records.append(rec)
            status_tag = "PASS" if checks["passed"] else "FAIL"
            print(
                f"  [{status_tag}] {case['id']} | route={rec['selected_route']:14s} | "
                f"eval={str(rec['initial_eval_status']):9s}->{str(rec['final_eval_status']):9s} | "
                f"retry={str(rec['corrective_triggered']):5s} | abstain={str(rec['should_abstain']):5s} | "
                f"total={rec['latencies_ms']['total_ms']:.1f}ms | {case['query']}",
                flush=True,
            )
            if idx < len(TEST_CASES):
                time.sleep(2.5)

        passed_total = sum(1 for r in records if r["checks"]["passed"])
        roadmap_records = [r for r in records if r["tag"] == "roadmap"]
        roadmap_passed = sum(1 for r in roadmap_records if r["checks"]["passed"])

        print("\n" + "-" * 108)
        print("| ID | Query | Route | Strategy | Init Eval | Retry | Final Eval | Abstain | Total (ms) | Result |")
        print("| :--- | :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |")
        for r in records:
            res_str = "PASS" if r["checks"]["passed"] else "FAIL"
            print(
                f"| {r['id']} | {r['query'][:42]} | `{r['selected_route']}` | "
                f"`{r['retrieval_strategy_used']}` | `{r['initial_eval_status']}` | "
                f"`{r['corrective_triggered']}` | `{r['final_eval_status']}` | "
                f"`{r['should_abstain']}` | {r['latencies_ms']['total_ms']:.1f} | **{res_str}** |"
            )

        print(f"\nRoadmap 6/6 Pass Rate : {roadmap_passed}/{len(roadmap_records)} ({roadmap_passed/len(roadmap_records)*100:.1f}%)")
        print(f"Overall 9/9 Pass Rate : {passed_total}/{len(records)} ({passed_total/len(records)*100:.1f}%)")

        out_path = os.path.join(ROOT_DIR, "scratch", "benchmark_day8_results.json")
        os.makedirs(os.path.dirname(out_path), exist_ok=True)
        payload = {
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
            "corpus": os.path.basename(corpus_path),
            "indexed_chunks": len(chunks),
            "summary": {
                "total_cases": len(records),
                "total_passed": passed_total,
                "overall_pass_rate_pct": round((passed_total / len(records)) * 100.0, 1),
                "roadmap_cases": len(roadmap_records),
                "roadmap_passed": roadmap_passed,
                "roadmap_pass_rate_pct": round((roadmap_passed / len(roadmap_records)) * 100.0, 1),
                "max_retries_cap_respected": all(r["retry_count"] <= 1 for r in records),
            },
            "results": records,
        }
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)
        print(f"\n[OK] Full Day 8 traces saved to: {out_path}", flush=True)


if __name__ == "__main__":
    main()
