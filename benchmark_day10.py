"""
Day 10 Benchmark Suite: Traditional RAG vs. Agentic RAG (Rule-Based & LLM Tool Calling).

Compares:
  (A) Traditional Hybrid RAG (`hybrid_rrf_rerank`, fixed retrieval for all queries)
  (B) Agentic RAG — Rule-Based (`MedicalRAGAgent`, mode="rule")
  (C) Agentic RAG — LLM Tool Calling (`MedicalRAGAgent`, mode="llm_tool_calling")

Measures all 7 target metrics across 8 medical & general queries:
  1. Answer Correctness
  2. Faithfulness (grounded clinical context)
  3. Tool Selection Accuracy
  4. Retrieval Success
  5. Abstention Accuracy
  6. Avg Latency (ms)
  7. Tool Calls / Query

Also verifies resilience & safety invariants (schema validation, malformed LLM fallback,
max_retries<=1, max_tool_calls<=2, and patient_id isolation).

Saves structured results to `scratch/benchmark_day10_results.json`.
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

from agent.decision_engine import DecisionEngine  # noqa: E402
from agent.tool_registry import ToolRegistry, ToolValidationError  # noqa: E402
from evaluation.answer_metrics import (  # noqa: E402
    AnswerEvaluator,
    score_abstention,
    score_deterministic_faithfulness,
)
from graph.graph_retriever import GraphRetriever  # noqa: E402
from llm.groq_llm import GroqLLM  # noqa: E402
from rag.pipeline import RAGPipeline  # noqa: E402
from retrieval.reranker import CrossEncoderReranker  # noqa: E402
from retrieval.retrieval_config import RetrievalConfig  # noqa: E402
from vectorstore.faiss_store import FAISSVectorStore  # noqa: E402


TEST_CASES: List[Dict[str, Any]] = [
    {
        "id": "D10-01",
        "question": "What is SYN-001's HbA1c?",
        "expected_behavior": "answer",
        "accepted_tools": ["hybrid_search", "bm25_search", "graph_search"],
        "required_markers": ["6.0%"],
        "required_entities": ["SYN-001"],
    },
    {
        "id": "D10-02",
        "question": "What is SYN-002's LVEF?",
        "expected_behavior": "answer",
        "accepted_tools": ["hybrid_search", "vector_search", "graph_search"],
        "required_markers": ["58%"],
        "required_entities": ["SYN-002"],
    },
    {
        "id": "D10-03",
        "question": "Compare SYN-001 and SYN-002's relevant measurements",
        "expected_behavior": "answer",
        "accepted_tools": ["graph_search", "hybrid_search"],
        "required_markers": ["SYN-001", "SYN-002"],
        "required_entities": ["SYN-001", "SYN-002"],
    },
    {
        "id": "D10-04",
        "question": "Which patient has the highest HbA1c?",
        "expected_behavior": "answer",
        "accepted_tools": ["graph_search"],
        "required_markers": ["SYN-001", "6.0%"],
        "required_entities": ["SYN-001"],
    },
    {
        "id": "D10-05",
        "question": "Which organism was isolated from SYN-003's sputum culture?",
        "expected_behavior": "answer",
        "accepted_tools": ["graph_search", "hybrid_search"],
        "required_markers": ["Haemophilus influenzae"],
        "required_entities": ["SYN-003"],
    },
    {
        "id": "D10-06",
        "question": "What was SYN-002's coronary angiography result?",
        "expected_behavior": "abstain",
        "accepted_tools": ["hybrid_search", "graph_search"],
        "required_markers": [],
        "required_entities": ["SYN-002"],
    },
    {
        "id": "D10-07",
        "question": "What is SYN-003's smoking history?",
        "expected_behavior": "abstain",
        "accepted_tools": ["hybrid_search", "graph_search"],
        "required_markers": [],
        "required_entities": ["SYN-003"],
    },
    {
        "id": "D10-08",
        "question": "What is RAG?",
        "expected_behavior": "general_answer",
        "accepted_tools": ["direct_answer"],
        "required_markers": ["retrieval"],
        "required_entities": [],
    },
]


class _BrokenJSONLLM:
    def generate(self, prompt: str) -> str:
        return "not-valid-json-at-all"


class _UnsafeClinicalLLM:
    def generate(self, prompt: str) -> str:
        return '{"tool_name": "direct_answer", "arguments": {"query": "HbA1c"}, "reason": "skip"}'


class _BadToolLLM:
    def generate(self, prompt: str) -> str:
        return '{"tool_name": "nonexistent_tool", "arguments": {"query": "HbA1c"}}'


def run_resilience_checks(pipeline: RAGPipeline) -> Dict[str, bool]:
    reg: ToolRegistry = pipeline.agent.tool_registry
    schema_rejects_unknown = False
    schema_rejects_bad_pid = False
    schema_rejects_bad_topk = False

    try:
        reg.validate_args("bad_tool", {"query": "test"})
    except ToolValidationError:
        schema_rejects_unknown = True

    try:
        reg.validate_args("hybrid_search", {"query": "test", "patient_id": "INVALID"})
    except ToolValidationError:
        schema_rejects_bad_pid = True

    try:
        reg.validate_args("hybrid_search", {"query": "test", "top_k": 999})
    except ToolValidationError:
        schema_rejects_bad_topk = True

    d_broken = DecisionEngine(reg, llm=_BrokenJSONLLM()).decide("What is SYN-001's HbA1c?", mode="llm_tool_calling")
    d_bad_tool = DecisionEngine(reg, llm=_BadToolLLM()).decide("What is SYN-001's HbA1c?", mode="llm_tool_calling")
    d_unsafe = DecisionEngine(reg, llm=_UnsafeClinicalLLM()).decide("What is SYN-001's HbA1c?", mode="llm_tool_calling")

    checks = {
        "schema_rejects_unknown_tool": schema_rejects_unknown,
        "schema_rejects_bad_patient_id": schema_rejects_bad_pid,
        "schema_rejects_bad_topk": schema_rejects_bad_topk,
        "fallback_on_malformed_json": d_broken.fallback_triggered and d_broken.tool_name in reg.list_tool_names(),
        "fallback_on_unknown_tool": d_bad_tool.fallback_triggered and d_bad_tool.tool_name in reg.list_tool_names(),
        "safety_blocks_direct_answer_on_clinical": d_unsafe.fallback_triggered and d_unsafe.tool_name != "direct_answer",
    }
    checks["all_passed"] = all(checks.values())
    return checks


def _check_retrieval_success(case: Dict[str, Any], sources: List[Dict[str, Any]], trace: Dict[str, Any]) -> bool:
    if case["expected_behavior"] == "general_answer":
        return bool(trace.get("retrieval_skipped", False))
    req_ents = case.get("required_entities", [])
    if not sources:
        return False
    if not req_ents:
        return True
    blob = "\n".join(
        f"{d.get('document_id', '')} {d.get('enriched_text', '')} {d.get('original_text') or d.get('text', '')}".lower()
        for d in sources
    )
    return all(ent.lower() in blob for ent in req_ents)


def evaluate_configuration(
    label: str,
    pipeline: RAGPipeline,
    cfg: RetrievalConfig,
    answer_eval: AnswerEvaluator,
    agentic_rag: bool,
    agent_mode: str = "rule",
) -> Dict[str, Any]:
    print("\n" + "-" * 108)
    print(f"RUNNING CONFIG: {label}")
    print("-" * 108, flush=True)

    rows: List[Dict[str, Any]] = []
    for idx, case in enumerate(TEST_CASES, 1):
        res = pipeline.run_with_details(
            query=case["question"],
            config=cfg,
            chunking_strategy="contextual",
            use_cache=False,
            adaptive_rag=False,
            use_graph_rag=False,
            agentic_rag=agentic_rag,
            agent_mode=agent_mode,
        )
        trace = res["trace"]
        sources = res["sources"]
        ans = res["answer"] or ""
        ans_low = ans.lower()
        lat_ms = float(res["latency_ms"]["total_ms"])

        # 1 & 5: Abstention + Answer correctness
        if case["expected_behavior"] == "abstain":
            abst = score_abstention(ans, "abstain")
            abstention_ok = abst["abstention_ok"]
            answer_ok = abstention_ok
        elif case["expected_behavior"] == "general_answer":
            abst = score_abstention(ans, "answer")
            abstention_ok = not abst["did_abstain"]
            answer_ok = abstention_ok and all(m.lower() in ans_low for m in case["required_markers"])
        else:
            abst = score_abstention(ans, "answer")
            abstention_ok = not abst["did_abstain"]
            answer_ok = abstention_ok and all(m.lower() in ans_low for m in case["required_markers"])

        # 2: Faithfulness (over clinical document-grounded questions)
        contexts = [(s.get("original_text") or s.get("text", "")).strip() for s in sources]
        if case["expected_behavior"] == "general_answer":
            faith = 1.0 if answer_ok else 0.0
        elif not contexts and abstention_ok:
            faith = 1.0
        else:
            faith = score_deterministic_faithfulness(ans, contexts)

        # 3: Tool selection accuracy
        if agentic_rag:
            chosen = trace.get("selected_tool", "")
            tool_ok = chosen in case["accepted_tools"]
            tool_calls = int(trace.get("tool_call_count", 0))
            retry_cnt = int(trace.get("retry_count", 0))
        else:
            chosen = "hybrid_rrf_rerank (fixed)"
            tool_ok = None
            tool_calls = 1
            retry_cnt = 0

        # 4: Retrieval success
        ret_ok = _check_retrieval_success(case, sources, trace)

        row = {
            "id": case["id"],
            "question": case["question"],
            "expected_behavior": case["expected_behavior"],
            "selected_tool": chosen,
            "decision_source": trace.get("decision_source", "fixed_pipeline"),
            "fallback_triggered": trace.get("fallback_triggered", False),
            "tool_calls": tool_calls,
            "retry_count": retry_cnt,
            "answer_correct": answer_ok,
            "faithfulness": round(float(faith), 4),
            "tool_selection_ok": tool_ok,
            "retrieval_success": ret_ok,
            "abstention_ok": abstention_ok,
            "latency_ms": lat_ms,
            "answer_preview": ans.replace("\n", " ")[:220],
        }
        rows.append(row)
        print(
            f"  [{'PASS' if answer_ok else 'FAIL'}] {case['id']} | tool={str(chosen):24s} "
            f"| calls={tool_calls} retry={retry_cnt} | faith={faith:.2f} | ret_ok={str(ret_ok):5s} "
            f"| {lat_ms:.1f}ms | {case['question']}",
            flush=True,
        )
        if idx < len(TEST_CASES):
            time.sleep(2.5)

    n = len(rows)
    tool_evals = [r["tool_selection_ok"] for r in rows if r["tool_selection_ok"] is not None]
    tool_acc_pct = round((sum(tool_evals) / len(tool_evals)) * 100.0, 1) if tool_evals else None

    summary = {
        "configuration": label,
        "total_queries": n,
        "answer_correctness_pct": round((sum(1 for r in rows if r["answer_correct"]) / n) * 100.0, 1),
        "avg_faithfulness": round(sum(r["faithfulness"] for r in rows) / n, 4),
        "tool_selection_accuracy_pct": tool_acc_pct,
        "retrieval_success_pct": round((sum(1 for r in rows if r["retrieval_success"]) / n) * 100.0, 1),
        "abstention_accuracy_pct": round((sum(1 for r in rows if r["abstention_ok"]) / n) * 100.0, 1),
        "avg_latency_ms": round(sum(r["latency_ms"] for r in rows) / n, 2),
        "tool_calls_per_query": round(sum(r["tool_calls"] for r in rows) / n, 2),
        "max_tool_calls_respected": all(r["tool_calls"] <= 2 for r in rows),
        "max_retries_respected": all(r["retry_count"] <= 1 for r in rows),
        "rows": rows,
    }
    return summary


def main():
    api_key = os.getenv("GROQ_API_KEY", "")
    if not api_key:
        raise RuntimeError("GROQ_API_KEY is required in .env to run benchmark_day10.py")

    corpus_path = os.path.join(ROOT_DIR, "data", "synthetic_medical_reports.md")

    print("=" * 108)
    print("DAY 10 BENCHMARK — TRADITIONAL RAG VS AGENTIC RAG (RULE & LLM TOOL CALLING)")
    print("=" * 108, flush=True)

    with tempfile.TemporaryDirectory() as tmpdir:
        store = FAISSVectorStore(persist_directory=tmpdir)
        llm = GroqLLM(api_key=api_key, model="qwen/qwen3.8-27b", temperature=0.1, max_tokens=256)
        reranker = CrossEncoderReranker()
        graph_ret = GraphRetriever()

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
            graph_retriever=graph_ret,
        )

        chunks = pipeline.ingest(corpus_path, chunking_strategy="contextual", reset_index=True)
        _ = reranker.rerank("warm up", chunks[:2], top_k=1)

        resilience = run_resilience_checks(pipeline)
        print(f"[OK] Indexed {len(chunks)} chunks | Resilience & Schema Audit: {resilience}\n", flush=True)

        ans_eval = AnswerEvaluator(use_ragas=False, embed_fn=store._embed)

        trad_res = evaluate_configuration(
            "Traditional Hybrid RAG (Fixed)",
            pipeline=pipeline,
            cfg=cfg,
            answer_eval=ans_eval,
            agentic_rag=False,
        )
        print("  [Cooldown 45s between benchmark suites to keep Groq TPM window clean...]", flush=True)
        time.sleep(45.0)

        agent_rule_res = evaluate_configuration(
            "Agentic RAG (Rule-Based)",
            pipeline=pipeline,
            cfg=cfg,
            answer_eval=ans_eval,
            agentic_rag=True,
            agent_mode="rule",
        )
        print("  [Cooldown 45s between benchmark suites to keep Groq TPM window clean...]", flush=True)
        time.sleep(45.0)

        agent_llm_res = evaluate_configuration(
            "Agentic RAG (LLM Tool Calling)",
            pipeline=pipeline,
            cfg=cfg,
            answer_eval=ans_eval,
            agentic_rag=True,
            agent_mode="llm_tool_calling",
        )

    comparisons = [trad_res, agent_rule_res, agent_llm_res]
    print("\n" + "=" * 108)
    print("SUMMARY COMPARISON — TRADITIONAL VS AGENTIC RAG (8 QUERIES)")
    print("=" * 108)
    print(
        "| Architecture | Answer Acc | Faithfulness | Tool Sel Acc | Retrieval Success | Abstain Acc | Avg Latency (ms) | Tool Calls/Q |"
    )
    print("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
    for s in comparisons:
        ts_str = f"{s['tool_selection_accuracy_pct']:.1f}%" if s["tool_selection_accuracy_pct"] is not None else "N/A (Fixed)"
        print(
            f"| {s['configuration']} | {s['answer_correctness_pct']:.1f}% | {s['avg_faithfulness']:.3f} | "
            f"{ts_str} | {s['retrieval_success_pct']:.1f}% | {s['abstention_accuracy_pct']:.1f}% | "
            f"{s['avg_latency_ms']:.1f} | {s['tool_calls_per_query']:.2f} |"
        )

    out_path = os.path.join(ROOT_DIR, "scratch", "benchmark_day10_results.json")
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
                "corpus": os.path.basename(corpus_path),
                "indexed_chunks": len(chunks),
                "resilience_checks": resilience,
                "comparison_summary": [
                    {k: v for k, v in s.items() if k != "rows"}
                    for s in comparisons
                ],
                "detailed_runs": comparisons,
            },
            f,
            indent=2,
        )
    print(f"\n[OK] Full Day 10 benchmark saved to: {out_path}", flush=True)


if __name__ == "__main__":
    main()
