"""
Day 11 Benchmark Suite: Day 10 Single-Agent RAG vs. Day 11 Multi-Agent LangGraph RAG.

Evaluates the 5 Day 11 roadmap questions (`SYN-001` HbA1c, `SYN-002` LVEF, `SYN-003` sputum
organism, `SYN-002` angiography abstention, and `Compare SYN-001 and SYN-002 findings.`) across:
  1. Answer Accuracy (%)
  2. Faithfulness
  3. Agent / Tool Routing Accuracy (%)
  4. Execution Time (ms)
  5. Token / LLM Call Usage (LLM calls/q + avg tokens/q)
  6. Failure Rate (%)
  7. Traceability (%) & Patient Isolation Audit

Saves detailed JSON traces to `scratch/benchmark_day11_results.json`.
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
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

load_dotenv(os.path.join(ROOT_DIR, ".env"))

from evaluation.answer_metrics import (  # noqa: E402
    ABSTENTION_MARKERS,
    score_abstention,
    score_deterministic_faithfulness,
)
from llm.groq_llm import GroqLLM  # noqa: E402
from rag.pipeline import RAGPipeline  # noqa: E402
from retrieval.reranker import CrossEncoderReranker  # noqa: E402
from retrieval.retrieval_config import RetrievalConfig  # noqa: E402
from vectorstore.faiss_store import FAISSVectorStore  # noqa: E402


DAY11_ABSTENTION_MARKERS = ABSTENTION_MARKERS + (
    "insufficient evidence found to answer this question",
)

TEST_CASES: List[Dict[str, Any]] = [
    {
        "id": "D11-01",
        "question": "What is SYN-001's HbA1c?",
        "expected_behavior": "answer",
        "expected_task_type": "single_patient_lookup",
        "accepted_day10_tools": ["hybrid_search", "bm25_search", "graph_search"],
        "authorized_patient_ids": ["SYN-001"],
        "required_markers": ["6.0%"],
    },
    {
        "id": "D11-02",
        "question": "What is SYN-002's LVEF?",
        "expected_behavior": "answer",
        "expected_task_type": "single_patient_lookup",
        "accepted_day10_tools": ["hybrid_search", "vector_search", "graph_search"],
        "authorized_patient_ids": ["SYN-002"],
        "required_markers": ["58%"],
    },
    {
        "id": "D11-03",
        "question": "What organism was isolated from SYN-003's sputum culture?",
        "expected_behavior": "answer",
        "expected_task_type": "graph_relationship",
        "accepted_day10_tools": ["graph_search", "hybrid_search"],
        "authorized_patient_ids": ["SYN-003"],
        "required_markers": ["Haemophilus influenzae"],
    },
    {
        "id": "D11-04",
        "question": "What was SYN-002's angiography result?",
        "expected_behavior": "abstain",
        "expected_task_type": "single_patient_lookup",
        "accepted_day10_tools": ["hybrid_search", "graph_search"],
        "authorized_patient_ids": ["SYN-002"],
        "required_markers": [],
    },
    {
        "id": "D11-05",
        "question": "Compare SYN-001 and SYN-002 findings.",
        "expected_behavior": "answer",
        "expected_task_type": "multi_patient_comparison",
        "accepted_day10_tools": ["graph_search", "hybrid_search"],
        "authorized_patient_ids": ["SYN-001", "SYN-002"],
        "required_markers": ["SYN-001", "SYN-002"],
    },
]


def _check_patient_isolation(docs: List[Dict[str, Any]], authorized_ids: List[str]) -> bool:
    """Verify retrieved chunks only belong to authorized patient IDs (zero cross-patient leaks)."""
    if not authorized_ids or not docs:
        return True
    auth_set = set(authorized_ids)
    for d in docs:
        raw_doc_id = str(d.get("document_id", "")).strip().upper()
        # Graph chunks can span multiple authorized IDs comma-joined
        chunk_pids = {p.strip() for p in raw_doc_id.split(",") if p.strip().startswith("SYN-")}
        if chunk_pids and not chunk_pids.issubset(auth_set):
            return False
    return True


def _check_abstention_day11(answer: str, expected_behavior: str) -> bool:
    ans_low = (answer or "").lower()
    did_abstain = any(m in ans_low for m in DAY11_ABSTENTION_MARKERS)
    if expected_behavior == "abstain":
        return did_abstain
    return score_abstention(answer, "answer")["abstention_ok"]


def run_architecture(
    label: str,
    pipeline: RAGPipeline,
    cfg: RetrievalConfig,
    multi_agent: bool,
) -> Dict[str, Any]:
    print("\n" + "-" * 108)
    print(f"RUNNING: {label}")
    print("-" * 108, flush=True)

    rows: List[Dict[str, Any]] = []
    for idx, case in enumerate(TEST_CASES, 1):
        if pipeline.llm is not None:
            pipeline.llm.last_usage = {}

        res = pipeline.run_with_details(
            query=case["question"],
            config=cfg,
            chunking_strategy="contextual",
            use_cache=False,
            adaptive_rag=False,
            use_graph_rag=False,
            agentic_rag=(not multi_agent),
            agent_mode="rule",
            multi_agent_rag=multi_agent,
        )
        ans = res["answer"] or ""
        ans_low = ans.lower()
        docs = res["sources"]
        trace = res["trace"]
        total_ms = float(res["latency_ms"]["total_ms"])

        # 1. Answer accuracy & Abstention
        abstain_ok = _check_abstention_day11(ans, case["expected_behavior"])
        if case["expected_behavior"] == "abstain":
            answer_ok = abstain_ok
        else:
            answer_ok = abstain_ok and all(m.lower() in ans_low for m in case["required_markers"])

        # 2. Faithfulness
        contexts = [(d.get("original_text") or d.get("text", "")).strip() for d in docs]
        if case["expected_behavior"] == "abstain" and abstain_ok and not contexts:
            faith = 1.0
        else:
            faith = score_deterministic_faithfulness(ans, contexts)

        # 3. Routing Accuracy + Traceability + Token/LLM call counts
        if multi_agent:
            agent_trace = trace.get("agent_trace", [])
            routing_ok = (
                trace.get("task_type") == case["expected_task_type"]
                and set(trace.get("patient_ids", [])) == set(case["authorized_patient_ids"])
            )
            llm_calls = int(trace.get("llm_calls", 0))
            tokens_used = int(trace.get("tokens_used", 0))
            steps_ok = int(trace.get("steps_executed", 0)) <= 4
            nodes_seen = {t.get("node") for t in agent_trace}
            trace_ok = bool(
                {"supervisor", "retrieve", "analyze", "respond"}.issubset(nodes_seen)
                and steps_ok
            )
            errors = trace.get("errors", [])
            failed = bool(errors) or not steps_ok
            isolation_ok = _check_patient_isolation(
                trace.get("retrieved_documents", docs),
                case["authorized_patient_ids"],
            )
            route_label = f"{trace.get('task_type')} -> {len(agent_trace)} agents"
        else:
            selected_tool = trace.get("selected_tool", "")
            routing_ok = selected_tool in case["accepted_day10_tools"]
            llm_calls = 0 if trace.get("should_abstain") else 1
            usage = getattr(pipeline.llm, "last_usage", None) or {}
            tokens_used = int(usage.get("total_tokens") or 0) if llm_calls > 0 else 0
            trace_ok = bool(trace.get("selected_tool") and trace.get("tool_calls_made") is not None)
            failed = any(tc.get("status") != "ok" for tc in trace.get("tool_calls_made", []))
            isolation_ok = _check_patient_isolation(docs, case["authorized_patient_ids"])
            route_label = f"tool={selected_tool}"

        row = {
            "id": case["id"],
            "question": case["question"],
            "expected_behavior": case["expected_behavior"],
            "route_summary": route_label,
            "answer_accuracy": answer_ok,
            "faithfulness": round(float(faith), 4),
            "routing_accuracy": routing_ok,
            "execution_time_ms": total_ms,
            "llm_calls": llm_calls,
            "tokens_used": tokens_used,
            "failed": failed,
            "traceable": trace_ok,
            "patient_isolation_ok": isolation_ok,
            "answer_preview": ans.replace("\n", " ")[:220],
            "trace": trace,
        }
        rows.append(row)
        print(
            f"  [{'PASS' if answer_ok else 'FAIL'}] {case['id']} | {route_label:36s} | "
            f"faith={faith:.2f} | llm={llm_calls} tok={tokens_used:4d} | iso={str(isolation_ok):5s} | "
            f"{total_ms:.1f}ms | {case['question']}",
            flush=True,
        )
        if idx < len(TEST_CASES):
            time.sleep(2.5)

    n = len(rows)
    return {
        "architecture": label,
        "total_queries": n,
        "answer_accuracy_pct": round((sum(1 for r in rows if r["answer_accuracy"]) / n) * 100.0, 1),
        "avg_faithfulness": round(sum(r["faithfulness"] for r in rows) / n, 4),
        "agent_routing_accuracy_pct": round((sum(1 for r in rows if r["routing_accuracy"]) / n) * 100.0, 1),
        "avg_execution_time_ms": round(sum(r["execution_time_ms"] for r in rows) / n, 2),
        "avg_llm_calls_per_query": round(sum(r["llm_calls"] for r in rows) / n, 2),
        "avg_tokens_per_query": round(sum(r["tokens_used"] for r in rows) / n, 1),
        "failure_rate_pct": round((sum(1 for r in rows if r["failed"]) / n) * 100.0, 1),
        "traceability_pct": round((sum(1 for r in rows if r["traceable"]) / n) * 100.0, 1),
        "patient_isolation_pct": round((sum(1 for r in rows if r["patient_isolation_ok"]) / n) * 100.0, 1),
        "rows": rows,
    }


def main():
    api_key = os.getenv("GROQ_API_KEY", "")
    if not api_key:
        raise RuntimeError("GROQ_API_KEY is required in .env to run benchmark_day11.py")

    corpus_path = os.path.join(ROOT_DIR, "data", "synthetic_medical_reports.md")

    print("=" * 108)
    print("DAY 11 BENCHMARK — DAY 10 SINGLE-AGENT VS DAY 11 MULTI-AGENT LANGGRAPH RAG")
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
        chunks = pipeline.ingest(corpus_path, chunking_strategy="contextual", reset_index=True)
        _ = reranker.rerank("warm up", chunks[:2], top_k=1)
        print(f"[OK] Indexed {len(chunks)} contextual chunks.\n", flush=True)

        day10_summary = run_architecture(
            "Day 10 Single-Agent RAG (Rule)",
            pipeline=pipeline,
            cfg=cfg,
            multi_agent=False,
        )

        print("\n  [Cooldown 35s to reset Groq TPM window for Day 11 Multi-Agent run...]", flush=True)
        time.sleep(35.0)

        day11_summary = run_architecture(
            "Day 11 Multi-Agent LangGraph RAG",
            pipeline=pipeline,
            cfg=cfg,
            multi_agent=True,
        )

    summaries = [day10_summary, day11_summary]
    print("\n" + "=" * 108)
    print("DAY 10 VS DAY 11 SUMMARY TABLE (5 ROADMAP QUESTIONS)")
    print("=" * 108)
    print(
        "| Architecture | Answer Acc | Faithfulness | Routing Acc | Avg Time (ms) | LLM Calls/Q | Tokens/Q | Failure Rate | Traceability | Isolation |"
    )
    print("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
    for s in summaries:
        print(
            f"| {s['architecture']} | {s['answer_accuracy_pct']:.1f}% | {s['avg_faithfulness']:.3f} | "
            f"{s['agent_routing_accuracy_pct']:.1f}% | {s['avg_execution_time_ms']:.1f} | "
            f"{s['avg_llm_calls_per_query']:.2f} | {s['avg_tokens_per_query']:.1f} | "
            f"{s['failure_rate_pct']:.1f}% | {s['traceability_pct']:.1f}% | {s['patient_isolation_pct']:.1f}% |"
        )

    out_path = os.path.join(ROOT_DIR, "scratch", "benchmark_day11_results.json")
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
                "corpus": os.path.basename(corpus_path),
                "indexed_chunks": len(chunks),
                "comparison_summary": [
                    {k: v for k, v in s.items() if k != "rows"}
                    for s in summaries
                ],
                "detailed_runs": summaries,
            },
            f,
            indent=2,
        )
    print(f"\n[OK] Full Day 11 benchmark saved to: {out_path}", flush=True)


if __name__ == "__main__":
    main()
