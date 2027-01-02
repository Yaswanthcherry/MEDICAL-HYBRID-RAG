"""
Day 13 Benchmark & Verification Suite:
Advanced LangGraph — Parallel Fan-Out/Fan-In Subgraphs, Conditional Routing,
Reusable Evidence Validation Subgraph, and Node-Level Error Recovery.

Tests and benchmarks:
1. Suite 1 — Conditional Routing & HITL Compatibility:
   - General knowledge query ("What is RAG?") -> `general_direct` (bypasses retrieval)
   - Single-patient lookup ("What is SYN-001's HbA1c?") -> `parallel_clinical` -> `analyze`
   - Multi-patient comparison ("Compare SYN-001 and SYN-002 findings.") -> `parallel_clinical`
   - Undocumented-fact abstention ("What was SYN-002's angiography result?") -> `abstain_fast` (0 LLM analysis calls)
   - MemorySaver checkpoint + HITL `interrupt()` / `Command(resume=...)` across both branches
2. Suite 2 — Day 11 Sequential vs. Day 13 Parallel Execution Benchmark:
   - 5 clinical queries run under `execution_mode="sequential"` vs `execution_mode="parallel"`
   - Measures retrieval/fan-out latency, total latency, speedup, answer accuracy, and faithfulness
3. Suite 3 — Fault Tolerance & Node Error Recovery:
   - Simulates an exception in the `Graph` retrieval branch (`RuntimeError`)
   - Verifies `node_errors` captures the fault while `Dense` + `BM25` deliver grounded answers with 0 crashes

Saves detailed JSON to `scratch/benchmark_day13_results.json`.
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

from llm.groq_llm import GroqLLM  # noqa: E402
from rag.pipeline import RAGPipeline  # noqa: E402
from retrieval.reranker import CrossEncoderReranker  # noqa: E402
from retrieval.retrieval_config import RetrievalConfig  # noqa: E402
from tools.retrieval_tools import bm25_search_tool, vector_search_tool  # noqa: E402
from vectorstore.faiss_store import FAISSVectorStore  # noqa: E402


def _check_markers(answer: str, markers: List[str], abstain: bool = False) -> bool:
    low = (answer or "").lower()
    if abstain:
        return any(
            kw in low
            for kw in (
                "insufficient evidence",
                "not documented",
                "does not contain",
                "no coronary angiography",
                "cannot be verified",
                "not recorded",
                "abstain",
            )
        )
    return all(m.lower() in low for m in markers)


def _check_faithful(answer: str, sources: List[Dict[str, Any]], abstain: bool = False) -> bool:
    if abstain:
        return _check_markers(answer, [], abstain=True)
    if not sources:
        return False
    source_blob = "\n".join(str(s.get("text", "") or s.get("original_text", "")) for s in sources).lower()
    # Grounding sanity: answer must not assert unsupported angiography or smoking claims
    low = (answer or "").lower()
    if "angiography showed" in low or "smoking history of" in low:
        return False
    # Check key numeric tokens or entity IDs appear in sources
    for tok in ("syn-001", "syn-002", "syn-003", "6.0%", "58%", "haemophilus"):
        if tok in low and tok not in source_blob:
            return False
    return True


def main():
    api_key = os.getenv("GROQ_API_KEY", "")
    if not api_key:
        raise RuntimeError("GROQ_API_KEY is required in .env to run benchmark_day13.py")

    corpus_path = os.path.join(ROOT_DIR, "data", "synthetic_medical_reports.md")

    print("=" * 112)
    print("DAY 13 BENCHMARK — PARALLEL FAN-OUT SUBGRAPHS, CONDITIONAL ROUTING & FAULT TOLERANCE")
    print("=" * 112, flush=True)

    with tempfile.TemporaryDirectory() as tmpdir:
        store = FAISSVectorStore(persist_directory=tmpdir)
        llm = GroqLLM(api_key=api_key, model="qwen/qwen3.8-27b", temperature=0.1, max_tokens=512)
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
        _ = vector_search_tool(pipeline, "warm up", top_k=2)
        _ = bm25_search_tool(pipeline, "warm up", top_k=2)
        print(f"[OK] Indexed {len(chunks)} contextual chunks and warmed Dense/BM25/Reranker.\n", flush=True)

        # ── Suite 1: Conditional Routing & HITL Compatibility ───────────────
        print("-" * 112)
        print("SUITE 1: CONDITIONAL ROUTING & HITL COMPATIBILITY")
        print("-" * 112, flush=True)

        routing_specs = [
            {
                "id": "R1_general",
                "query": "What is RAG?",
                "expected_branch": "general_direct",
                "expected_node": "general_direct",
                "expected_abstain": False,
                "markers": ["retrieval", "generation"],
            },
            {
                "id": "R2_single_patient",
                "query": "What is SYN-001's HbA1c?",
                "expected_branch": "parallel_clinical",
                "expected_node": "analyze",
                "expected_abstain": False,
                "markers": ["6.0%"],
            },
            {
                "id": "R3_multi_hop",
                "query": "Compare SYN-001 and SYN-002 findings.",
                "expected_branch": "parallel_clinical",
                "expected_node": "analyze",
                "expected_abstain": False,
                "markers": ["SYN-001", "SYN-002"],
            },
            {
                "id": "R4_abstain_fast",
                "query": "What was SYN-002's angiography result?",
                "expected_branch": "parallel_clinical",
                "expected_node": "abstain_fast",
                "expected_abstain": True,
                "markers": [],
            },
        ]

        routing_results: List[Dict[str, Any]] = []
        for idx, spec in enumerate(routing_specs, 1):
            tid = f"d13_route_{idx}_{spec['id']}"
            res = pipeline.run_with_details(
                query=spec["query"],
                config=cfg,
                chunking_strategy="contextual",
                use_cache=False,
                multi_agent_rag=True,
                parallel_graph=True,
                thread_id=tid,
            )
            tr = res["trace"]
            nodes_seen = [t.get("node") for t in tr.get("agent_trace", [])]
            ans = res.get("answer", "")
            branch_ok = tr.get("route_branch") == spec["expected_branch"]
            node_ok = spec["expected_node"] in nodes_seen
            ans_ok = _check_markers(ans, spec["markers"], abstain=spec["expected_abstain"])
            if spec["id"] == "R4_abstain_fast":
                # Confirm 0 LLM calls when abstain_fast fires
                no_llm_waste = tr.get("llm_calls", 0) == 0
                passed = branch_ok and node_ok and ans_ok and no_llm_waste
            elif spec["id"] == "R1_general":
                retrieval_skipped = tr.get("retrieval_ms", 0.0) == 0.0 and tr.get("num_chunks", 0) == 0
                passed = branch_ok and node_ok and ans_ok and retrieval_skipped
            else:
                passed = branch_ok and node_ok and ans_ok

            row = {
                "id": spec["id"],
                "query": spec["query"],
                "route_branch": tr.get("route_branch"),
                "nodes_executed": nodes_seen,
                "llm_calls": tr.get("llm_calls", 0),
                "branch_latencies_ms": tr.get("branch_latencies_ms", {}),
                "total_ms": tr.get("total_ms", 0.0),
                "answer_preview": ans[:160],
                "passed": passed,
            }
            routing_results.append(row)
            print(
                f"  [{spec['id']}] pass={passed} | branch={row['route_branch']} | "
                f"nodes={nodes_seen} | llm_calls={row['llm_calls']} | total={row['total_ms']}ms",
                flush=True,
            )

        # HITL interrupt/resume compatibility across general_direct and parallel_clinical
        hitl_checks: Dict[str, Any] = {}
        for h_name, h_query in [("general_direct", "What is RAG?"), ("parallel_clinical", "What is SYN-001's HbA1c?")]:
            h_tid = f"d13_hitl_{h_name}"
            p1 = pipeline.run_with_details(
                query=h_query,
                config=cfg,
                use_cache=False,
                multi_agent_rag=True,
                parallel_graph=True,
                thread_id=h_tid,
                require_human_review=True,
            )
            r1 = pipeline.resume_review(thread_id=h_tid, decision="approved", reviewer="Dr. Day13", notes="Verified")
            h_ok = (
                p1.get("pending_review") is True
                and p1.get("approval_status") == "pending"
                and p1.get("reviewed_summary") == ""
                and r1.get("approval_status") == "approved"
                and bool(r1.get("reviewed_summary"))
            )
            hitl_checks[h_name] = {
                "pending_before_resume": p1.get("pending_review"),
                "approval_after_resume": r1.get("approval_status"),
                "route_branch": p1["trace"].get("route_branch"),
                "passed": h_ok,
            }
            print(
                f"  [HITL:{h_name}] pass={h_ok} | pending={p1.get('pending_review')} -> "
                f"resumed={r1.get('approval_status')}",
                flush=True,
            )

        # ── Suite 2: Day 11 Sequential vs. Day 13 Parallel Comparison ───────
        print("\n" + "-" * 112)
        print("SUITE 2: SEQUENTIAL (DAY 11) VS. PARALLEL FAN-OUT SUBGRAPH (DAY 13)")
        print("-" * 112, flush=True)

        benchmark_questions = [
            ("Q1", "What is SYN-001's HbA1c?", ["6.0%"], False),
            ("Q2", "What is SYN-002's LVEF?", ["58%"], False),
            ("Q3", "Which organism was isolated from SYN-003's sputum culture?", ["Haemophilus influenzae"], False),
            ("Q4", "What was SYN-002's angiography result?", [], True),
            ("Q5", "Compare SYN-001 and SYN-002 findings.", ["SYN-001", "SYN-002"], False),
        ]

        seq_rows: List[Dict[str, Any]] = []
        par_rows: List[Dict[str, Any]] = []

        for qid, qtext, markers, abstain in benchmark_questions:
            s_res = pipeline.run_with_details(
                query=qtext,
                config=cfg,
                use_cache=False,
                multi_agent_rag=True,
                orchestration_mode="sequential",
                thread_id=f"seq_{qid}",
            )
            s_tr = s_res["trace"]
            s_acc = _check_markers(s_res.get("answer", ""), markers, abstain=abstain)
            s_faith = _check_faithful(s_res.get("answer", ""), s_res.get("sources", []), abstain=abstain)
            seq_rows.append({
                "qid": qid,
                "query": qtext,
                "accurate": s_acc,
                "faithful": s_faith,
                "retrieval_ms": float(s_tr.get("retrieval_ms", 0.0)),
                "llm_ms": float(s_tr.get("llm_ms", 0.0)),
                "total_ms": float(s_tr.get("total_ms", 0.0)),
                "llm_calls": int(s_tr.get("llm_calls", 0)),
                "answer_preview": (s_res.get("answer") or "")[:140],
            })

            p_res = pipeline.run_with_details(
                query=qtext,
                config=cfg,
                use_cache=False,
                multi_agent_rag=True,
                orchestration_mode="parallel",
                thread_id=f"par_{qid}",
            )
            p_tr = p_res["trace"]
            p_acc = _check_markers(p_res.get("answer", ""), markers, abstain=abstain)
            p_faith = _check_faithful(p_res.get("answer", ""), p_res.get("sources", []), abstain=abstain)
            par_rows.append({
                "qid": qid,
                "query": qtext,
                "accurate": p_acc,
                "faithful": p_faith,
                "retrieval_ms": float(p_tr.get("retrieval_ms", 0.0)),
                "parallel_wall_ms": float(p_tr.get("parallel_wall_ms", 0.0)),
                "branch_latencies_ms": p_tr.get("branch_latencies_ms", {}),
                "llm_ms": float(p_tr.get("llm_ms", 0.0)),
                "total_ms": float(p_tr.get("total_ms", 0.0)),
                "llm_calls": int(p_tr.get("llm_calls", 0)),
                "answer_preview": (p_res.get("answer") or "")[:140],
            })

            print(
                f"  [{qid}] SEQ: acc={s_acc}, ret={s_tr.get('retrieval_ms', 0):.1f}ms, tot={s_tr.get('total_ms', 0):.1f}ms | "
                f"PAR: acc={p_acc}, ret={p_tr.get('retrieval_ms', 0):.1f}ms (wall={p_tr.get('parallel_wall_ms', 0):.1f}ms), "
                f"tot={p_tr.get('total_ms', 0):.1f}ms",
                flush=True,
            )

        def _agg(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
            n = len(rows) or 1
            return {
                "accuracy_pct": round(100.0 * sum(1 for r in rows if r["accurate"]) / n, 1),
                "faithfulness_pct": round(100.0 * sum(1 for r in rows if r["faithful"]) / n, 1),
                "avg_retrieval_ms": round(sum(r["retrieval_ms"] for r in rows) / n, 2),
                "avg_llm_ms": round(sum(r["llm_ms"] for r in rows) / n, 2),
                "avg_total_ms": round(sum(r["total_ms"] for r in rows) / n, 2),
                "total_llm_calls": sum(r["llm_calls"] for r in rows),
            }

        seq_summary = _agg(seq_rows)
        par_summary = _agg(par_rows)

        # Compute sum of concurrent branch latencies vs parallel fan-out wall time across Q1..Q5
        sum_branch_ms = []
        wall_ms_list = []
        for r in par_rows:
            bl = r.get("branch_latencies_ms") or {}
            b_sum = sum(float(bl.get(k, 0.0)) for k in ("dense", "bm25", "graph"))
            sum_branch_ms.append(b_sum)
            fan_w = float(bl.get("fanout_wall", r.get("parallel_wall_ms", 0.0)))
            wall_ms_list.append(fan_w)
        avg_seq_branches_ms = round(sum(sum_branch_ms) / len(sum_branch_ms), 2)
        avg_par_wall_ms = round(sum(wall_ms_list) / len(wall_ms_list), 2)
        fanout_speedup = round(avg_seq_branches_ms / avg_par_wall_ms, 2) if avg_par_wall_ms > 0 else 1.0
        retrieval_stage_speedup = (
            round(seq_summary["avg_retrieval_ms"] / par_summary["avg_retrieval_ms"], 2)
            if par_summary["avg_retrieval_ms"] > 0
            else 1.0
        )
        e2e_speedup = (
            round(seq_summary["avg_total_ms"] / par_summary["avg_total_ms"], 2)
            if par_summary["avg_total_ms"] > 0
            else 1.0
        )

        # ── Suite 3: Simulated Branch Fault Tolerance ───────────────────────
        print("\n" + "-" * 112)
        print("SUITE 3: FAULT TOLERANCE — SIMULATED GRAPH WORKER EXCEPTION + RETRY RECOVERY")
        print("-" * 112, flush=True)

        fault_cases: List[Dict[str, Any]] = []
        orig_graph_retrieve = pipeline.graph_retriever.retrieve

        def _failing_graph_retrieve(*args, **kwargs):
            raise RuntimeError("Simulated Neo4j connection timeout during fan-out")

        pipeline.graph_retriever.retrieve = _failing_graph_retrieve
        try:
            for f_id, f_query, f_markers in [
                ("F1_single", "What is SYN-002's LVEF?", ["58%"]),
                ("F2_multi", "Compare SYN-001 and SYN-002 findings.", ["SYN-001", "SYN-002"]),
            ]:
                f_res = pipeline.run_with_details(
                    query=f_query,
                    config=cfg,
                    use_cache=False,
                    multi_agent_rag=True,
                    orchestration_mode="parallel",
                    thread_id=f"fault_{f_id}",
                )
                f_tr = f_res["trace"]
                n_errs = f_tr.get("node_errors", [])
                graph_err_logged = any(e.get("branch") == "graph" for e in n_errs)
                ans_ok = _check_markers(f_res.get("answer", ""), f_markers, abstain=False)
                passed = bool(graph_err_logged and ans_ok and f_tr.get("evidence_sufficient"))
                fault_cases.append({
                    "id": f_id,
                    "query": f_query,
                    "node_errors": n_errs,
                    "graph_error_isolated": graph_err_logged,
                    "branch_latencies_ms": f_tr.get("branch_latencies_ms", {}),
                    "answer_accurate": ans_ok,
                    "answer_preview": (f_res.get("answer") or "")[:140],
                    "passed": passed,
                })
                print(
                    f"  [{f_id}] pass={passed} | node_errors={len(n_errs)} (graph_isolated={graph_err_logged}) | "
                    f"answer_ok={ans_ok}",
                    flush=True,
                )
        finally:
            pipeline.graph_retriever.retrieve = orig_graph_retrieve

        all_passed = (
            all(r["passed"] for r in routing_results)
            and all(v["passed"] for v in hitl_checks.values())
            and par_summary["accuracy_pct"] == 100.0
            and par_summary["faithfulness_pct"] == 100.0
            and all(f["passed"] for f in fault_cases)
        )

        payload = {
            "benchmark": "day13_advanced_langgraph",
            "corpus": "data/synthetic_medical_reports.md",
            "chunks_indexed": len(chunks),
            "suite1_conditional_routing": routing_results,
            "suite1_hitl_compatibility": hitl_checks,
            "suite2_sequential_vs_parallel": {
                "sequential_summary": seq_summary,
                "parallel_summary": par_summary,
                "avg_sum_branch_ms": avg_seq_branches_ms,
                "avg_parallel_wall_ms": avg_par_wall_ms,
                "fanout_stage_speedup_x": fanout_speedup,
                "retrieval_stage_speedup_x": retrieval_stage_speedup,
                "end_to_end_speedup_x": e2e_speedup,
                "sequential_rows": seq_rows,
                "parallel_rows": par_rows,
            },
            "suite3_fault_tolerance": fault_cases,
            "all_suites_passed": all_passed,
        }

        out_path = os.path.join(ROOT_DIR, "scratch", "benchmark_day13_results.json")
        os.makedirs(os.path.dirname(out_path), exist_ok=True)
        with open(out_path, "w", encoding="utf-8") as fh:
            json.dump(payload, fh, indent=2)

        print("\n" + "=" * 112)
        print(
            f"SUMMARY | Routing Pass={sum(r['passed'] for r in routing_results)}/{len(routing_results)} | "
            f"HITL Pass={sum(v['passed'] for v in hitl_checks.values())}/{len(hitl_checks)} | "
            f"Seq Acc={seq_summary['accuracy_pct']}% (ret={seq_summary['avg_retrieval_ms']}ms, tot={seq_summary['avg_total_ms']}ms) vs "
            f"Par Acc={par_summary['accuracy_pct']}% (ret={par_summary['avg_retrieval_ms']}ms, tot={par_summary['avg_total_ms']}ms) | "
            f"Retrieval Speedup={retrieval_stage_speedup}x | Fault Recovery={sum(f['passed'] for f in fault_cases)}/{len(fault_cases)}"
        )
        print(f"Saved results to: {out_path}")
        print("=" * 112, flush=True)


if __name__ == "__main__":
    main()
