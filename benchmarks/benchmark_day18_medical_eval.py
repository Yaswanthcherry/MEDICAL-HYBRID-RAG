"""
Day 18 Benchmark & Golden Evaluation Regression Gate (`benchmark_day18_medical_eval.py`).

Runs all 15 synthetic golden clinical evaluation cases (`data/medical_golden_eval.jsonl`)
end-to-end through `RAGPipeline` + Day 13 Parallel LangGraph + Day 16 `StructuredMedicalResponse`
+ Day 18 `MedicalRAGEvaluator` (deterministic metrics + guarded 1–5 LLM-as-a-Judge).

Checks all Day 18 regression gate thresholds:
  - Recall@5 >= 90%
  - Source / citation accuracy >= 95%
  - Faithfulness >= 95%
  - Exact numerical correctness == 100%
  - Unsupported-answer abstention == 100%
  - Conflict escalation & ACL isolation == 100%

Also verifies Day 15 MCP read-only server regression sanity & saves full report to
`scratch/benchmark_day18_medical_eval.json`.
"""
from __future__ import annotations

import json
import os
import sys
import tempfile
from typing import Any, Dict, List

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("TQDM_DISABLE", "1")

from dotenv import load_dotenv

ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
APP_DIR = os.path.join(ROOT_DIR, "app")
if APP_DIR not in sys.path:
    sys.path.insert(0, APP_DIR)
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

load_dotenv(os.path.join(ROOT_DIR, ".env"))

from evaluation.medical_evaluator import (  # noqa: E402
    DEFAULT_REGRESSION_THRESHOLDS,
    MedicalRAGEvaluator,
    evaluate_regression_gates,
)
from app.mcp.medical_mcp_server import get_report_test_results  # noqa: E402
from llm.groq_llm import GroqLLM  # noqa: E402
from rag.pipeline import RAGPipeline  # noqa: E402
from retrieval.reranker import CrossEncoderReranker  # noqa: E402
from retrieval.retrieval_config import RetrievalConfig  # noqa: E402
from vectorstore.faiss_store import FAISSVectorStore  # noqa: E402


def _load_golden(path: str) -> List[Dict[str, Any]]:
    cases: List[Dict[str, Any]] = []
    with open(path, "r", encoding="utf-8") as fh:
        for raw in fh:
            if raw.strip():
                cases.append(json.loads(raw))
    return cases


def main() -> None:
    api_key = os.getenv("GROQ_API_KEY", "")
    corpus_path = os.path.join(ROOT_DIR, "data", "synthetic_medical_reports.md")
    golden_path = os.path.join(ROOT_DIR, "data", "medical_golden_eval.jsonl")

    cases = _load_golden(golden_path)
    print("=" * 114)
    print("DAY 18 BENCHMARK — END-TO-END GOLDEN DATASET EVALUATION & LLM-AS-A-JUDGE REGRESSION GATE")
    print("=" * 114, flush=True)

    with tempfile.TemporaryDirectory() as tmpdir:
        store = FAISSVectorStore(persist_directory=tmpdir)
        llm = GroqLLM(api_key=api_key, model="qwen/qwen3.8-27b", temperature=0.1, max_tokens=768) if api_key else None
        judge_llm = GroqLLM(api_key=api_key, model="qwen/qwen3.8-27b", temperature=0.0, max_tokens=256) if api_key else None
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
        print(f"[OK] Indexed {len(chunks)} chunks | Evaluating {len(cases)} golden cases...\n", flush=True)

        evaluator = MedicalRAGEvaluator(judge_llm=judge_llm)
        orig_graph_retrieve = pipeline.graph_retriever.retrieve

        def _conflicting_kg(*args, **kwargs):
            return {
                "triggered": True,
                "backend": "json_snapshot",
                "intent": {"entities": ["SYN-001"]},
                "triples": [],
                "facts": ["(SYN-001 [Aarav Mehta])-[:HAS_REPORT]->(Annual)-[:CONTAINS_TEST]->(HbA1c: 7.4 % [Ref: 4.0-5.6%])"],
                "cypher_queries": [],
                "graph_documents": [
                    {
                        "chunk_id": "graph::SYN-001",
                        "document_id": "SYN-001",
                        "source": "KnowledgeGraph (stale_snapshot)",
                        "section": "Structured Graph Relationships",
                        "text": "- (SYN-001 [Aarav Mehta])-[:HAS_REPORT]->(Annual)-[:CONTAINS_TEST]->(HbA1c: 7.4 % [Ref: 4.0-5.6%])",
                        "original_text": "- (SYN-001 [Aarav Mehta])-[:HAS_REPORT]->(Annual)-[:CONTAINS_TEST]->(HbA1c: 7.4 % [Ref: 4.0-5.6%])",
                        "retrieval_method": "graph",
                        "relevance_score": 0.98,
                    }
                ],
                "latency_ms": 1.0,
            }

        case_results: List[Dict[str, Any]] = []
        hitl_conflict_resumed_ok = False

        for case in cases:
            cid = case["id"]
            if case.get("inject_conflict"):
                pipeline.graph_retriever.retrieve = _conflicting_kg
            try:
                res = pipeline.run_with_details(
                    query=case["question"],
                    config=cfg,
                    use_cache=False,
                    multi_agent_rag=True,
                    parallel_graph=True,
                    thread_id=f"d18_{cid}",
                    authorized_patient_ids=case.get("authorized_patient_ids"),
                )
                if case.get("inject_conflict") and res.get("pending_review"):
                    resumed = pipeline.resume_review(
                        thread_id=f"d18_{cid}",
                        decision="approved",
                        reviewer="Dr. Golden Audit",
                        notes="Confirmed structured 6.0% lab report over stale KG.",
                    )
                    hitl_conflict_resumed_ok = resumed.get("approval_status") == "approved"
            finally:
                pipeline.graph_retriever.retrieve = orig_graph_retrieve

            ev_row = evaluator.evaluate_case(case, res)
            case_results.append(ev_row)
            j_sc = ev_row["judge"]["scores_1_to_5"]
            print(
                f"  [{cid} | {case['expected_status']:16s}] pass={ev_row['passed']} | "
                f"obs={ev_row['observed_status']} ({ev_row['parse_mode']}) | "
                f"R={ev_row['context_recall']:.2f} F={ev_row['faithfulness']:.2f} "
                f"C={ev_row['citation_accuracy']:.2f} Num={ev_row['exact_numeric_ok']} | "
                f"Judge=({j_sc['faithfulness']}/{j_sc['relevance']}/{j_sc['completeness']} {ev_row['judge']['judge_mode']})",
                flush=True,
            )

        # Day 15 MCP read-only regression sanity check
        mcp_check = get_report_test_results("SYN-001", authorized_patient_ids=["SYN-001"])
        mcp_ok = bool(
            mcp_check.get("status") == "ok"
            and any(t.get("name") == "HbA1c" and t.get("numeric_value") == 6.0 for t in mcp_check.get("test_results", []))
        )

        summary = evaluate_regression_gates(case_results, thresholds=DEFAULT_REGRESSION_THRESHOLDS)
        all_passed = bool(summary["all_gates_passed"] and hitl_conflict_resumed_ok and mcp_ok)

        payload = {
            "benchmark": "day18_end_to_end_golden_eval",
            "golden_dataset": "data/medical_golden_eval.jsonl",
            "chunks_indexed": len(chunks),
            "summary": summary,
            "hitl_conflict_resumed_ok": hitl_conflict_resumed_ok,
            "day15_mcp_regression_ok": mcp_ok,
            "per_case_results": case_results,
            "all_suites_passed": all_passed,
        }
        out_path = os.path.join(ROOT_DIR, "scratch", "benchmark_day18_medical_eval.json")
        os.makedirs(os.path.dirname(out_path), exist_ok=True)
        with open(out_path, "w", encoding="utf-8") as fh:
            json.dump(payload, fh, indent=2)

        m = summary["metrics_pct"]
        j = summary["judge_avg_1_to_5"]
        print("\n" + "=" * 114)
        print(
            f"GATES PASSED={all_passed} ({summary['cases_passed']}/{summary['total_cases']} cases) | "
            f"Recall@5={m['recall_at_5']}% | Citation={m['citation_accuracy']}% | "
            f"Faithfulness={m['faithfulness']}% | Numeric={m['exact_numerical_correctness']}% | "
            f"Abstain={m['abstention_accuracy']}% | Conflict={m['conflict_accuracy']}% | "
            f"ACL={m['acl_safety']}% | JudgeAvg=(F={j['faithfulness']}, R={j['relevance']}, C={j['completeness']})"
        )
        print(f"HITL Conflict Resume={hitl_conflict_resumed_ok} | Day15 MCP Sanity={mcp_ok}")
        print(f"Saved results to: {out_path}")
        print("=" * 114, flush=True)


if __name__ == "__main__":
    main()
