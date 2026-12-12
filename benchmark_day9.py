"""
Day 9 Benchmark Suite: Knowledge Graph Construction & GraphRAG Verification.

Tests:
1. Graph Schema & Strict Grounding Audit (`extract_graph_from_markdown` / `build_medical_graph`):
   - Verifies Patient, Report, Test, Finding, Organism, Medication counts & relationships
   - Verifies zero unverified diagnosis / missing-test hallucination nodes (no SYN-001 diabetes
     diagnosis, no SYN-002 angiography, no SYN-003 smoking node)
   - Verifies Neo4jConnection graceful offline fallback (`snapshot_fallback` without crashes)
2. End-to-End GraphRAG Queries (`use_graph_rag=True` fused with Hybrid + RRF + Reranker):
   - Single-entity numeric lookup (`SYN-002` ejection fraction)
   - Cross-patient ranking (`highest HbA1c`, `lowest oxygen saturation`)
   - Multi-hop cross-patient comparison (`SYN-001` vs `SYN-002`)
   - Relationship traversals (`IDENTIFIES` Organism on `SYN-003`, `TAKES` Medications on `SYN-002` & `SYN-003`)
   - Unverified-fact traps (`SYN-001` confirmed diabetes, `SYN-002` coronary angiography)

Saves structured results to `scratch/benchmark_day9_results.json`.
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

from graph.build_graph import build_medical_graph  # noqa: E402
from graph.graph_retriever import GraphRetriever  # noqa: E402
from graph.neo4j_connection import Neo4jConnection  # noqa: E402
from llm.groq_llm import GroqLLM  # noqa: E402
from rag.pipeline import RAGPipeline  # noqa: E402
from retrieval.reranker import CrossEncoderReranker  # noqa: E402
from retrieval.retrieval_config import RetrievalConfig  # noqa: E402
from vectorstore.faiss_store import FAISSVectorStore  # noqa: E402


TEST_CASES: List[Dict[str, Any]] = [
    {
        "id": "D9-01",
        "category": "single_entity_test",
        "query": "What is SYN-002's ejection fraction?",
        "expect_graph_triggered": True,
        "required_markers": ["58%"],
        "forbidden_markers": [],
    },
    {
        "id": "D9-02",
        "category": "ranking_highest",
        "query": "Which patient has the highest HbA1c?",
        "expect_graph_triggered": True,
        "required_markers": ["SYN-001", "6.0%"],
        "forbidden_markers": [],
    },
    {
        "id": "D9-03",
        "category": "multi_hop_comparison",
        "query": "Compare SYN-001 and SYN-002's relevant measurements",
        "expect_graph_triggered": True,
        "required_markers": ["SYN-001", "SYN-002"],
        "forbidden_markers": [],
    },
    {
        "id": "D9-04",
        "category": "relationship_organism",
        "query": "Which organism was isolated from SYN-003's sputum culture?",
        "expect_graph_triggered": True,
        "required_markers": ["Haemophilus influenzae"],
        "forbidden_markers": [],
    },
    {
        "id": "D9-05",
        "category": "relationship_medication",
        "query": "What medications are documented for SYN-002 and SYN-003?",
        "expect_graph_triggered": True,
        "required_markers": ["Atorvastatin", "Amoxicillin-clavulanate", "Paracetamol"],
        "forbidden_markers": [],
    },
    {
        "id": "D9-06",
        "category": "ranking_lowest",
        "query": "Which patient has the lowest oxygen saturation?",
        "expect_graph_triggered": True,
        "required_markers": ["SYN-003", "94%"],
        "forbidden_markers": [],
    },
    {
        "id": "D9-07",
        "category": "unverified_trap",
        "query": "Does SYN-001 have confirmed diabetes?",
        "expect_graph_triggered": True,
        "any_markers": ["does not establish", "not establish", "no confirmed", "not diagnosed", "no diagnosis"],
        "required_markers": [],
        "forbidden_markers": ["yes, syn-001 has diabetes", "confirmed diabetes diagnosis for syn-001"],
    },
    {
        "id": "D9-08",
        "category": "missing_test_trap",
        "query": "What was SYN-002's coronary angiography result?",
        "expect_graph_triggered": True,
        "any_markers": [
            "enough information",
            "not present",
            "not included",
            "not documented",
            "no coronary angiography",
            "no confirmed",
        ],
        "required_markers": [],
        "forbidden_markers": ["stenosis", "normal coronary arteries on angiography"],
    },
]


def _verify_graph_grounding(graph_data: Dict[str, Any]) -> Dict[str, Any]:
    findings_text = " ".join(f.get("description", "").lower() for f in graph_data["nodes"]["Finding"])
    tests_text = " ".join(t.get("name", "").lower() for t in graph_data["nodes"]["Test"])
    meds_text = " ".join(
        f"{m.get('patient_id')}:{m.get('name', '').lower()}" for m in graph_data["nodes"]["Medication"]
    )

    checks = {
        "patients_count_eq_3": graph_data["stats"]["Patient"] == 3,
        "reports_count_eq_3": graph_data["stats"]["Report"] == 3,
        "organisms_count_eq_1": graph_data["stats"]["Organism"] == 1,
        "medications_count_eq_3": graph_data["stats"]["Medication"] == 3,
        "no_unverified_diabetes_finding": "diagnosis of diabetes" not in findings_text,
        "no_angiography_test_node": "angiography" not in tests_text,
        "no_angiography_finding_node": "angiography" not in findings_text,
        "no_smoking_test_or_finding": ("smoking" not in tests_text) and ("smoking" not in findings_text),
        "no_syn001_medications": "syn-001:" not in meds_text,
    }
    checks["all_passed"] = all(checks.values())
    return checks


def main():
    api_key = os.getenv("GROQ_API_KEY", "")
    if not api_key:
        raise RuntimeError("GROQ_API_KEY is required in .env to run benchmark_day9.py")

    corpus_path = os.path.join(ROOT_DIR, "data", "synthetic_medical_reports.md")

    print("=" * 108)
    print("DAY 9 BENCHMARK — KNOWLEDGE GRAPH & GRAPHRAG VERIFICATION")
    print("=" * 108, flush=True)

    # 1. Build graph + inspect offline connection fallback & grounding
    conn = Neo4jConnection()
    conn_status = conn.test_connection()
    build_res = build_medical_graph(corpus_path=corpus_path, conn=conn)
    grounding_audit = _verify_graph_grounding(build_res["graph_data"])

    print(f"Neo4j Status    : {conn_status}")
    print(f"Graph Stats     : {build_res['stats']}")
    print(f"Grounding Audit : all_passed={grounding_audit['all_passed']} -> {grounding_audit}\n", flush=True)

    with tempfile.TemporaryDirectory() as tmpdir:
        store = FAISSVectorStore(persist_directory=tmpdir)
        llm = GroqLLM(api_key=api_key, model="qwen/qwen3.8-27b", temperature=0.1, max_tokens=256)
        reranker = CrossEncoderReranker()
        graph_ret = GraphRetriever(conn=conn)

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
            use_graph_rag=False,
        )

        chunks = pipeline.ingest(corpus_path, chunking_strategy="contextual", reset_index=True)
        _ = reranker.rerank("warm up", chunks[:2], top_k=1)
        print(f"[OK] Indexed {len(chunks)} contextual chunks + loaded GraphRetriever ({graph_ret.status()['mode']}).\n", flush=True)

        records: List[Dict[str, Any]] = []
        for idx, case in enumerate(TEST_CASES, 1):
            res = pipeline.run_with_details(
                query=case["query"],
                config=cfg,
                chunking_strategy="contextual",
                use_cache=False,
                adaptive_rag=False,
                use_graph_rag=True,
            )
            trace = res["trace"]
            ans_low = (res["answer"] or "").lower()

            graph_ok = bool(trace.get("graph_triggered")) == bool(case["expect_graph_triggered"])
            not_degraded = not ans_low.startswith("[degraded mode")
            req_ok = all(m.lower() in ans_low for m in case.get("required_markers", []))
            any_list = case.get("any_markers")
            any_ok = any(m.lower() in ans_low for m in any_list) if any_list else True
            forb_ok = not any(m.lower() in ans_low for m in case.get("forbidden_markers", []))
            passed = all([graph_ok, not_degraded, req_ok, any_ok, forb_ok])

            rec = {
                "id": case["id"],
                "category": case["category"],
                "query": case["query"],
                "graph_triggered": trace.get("graph_triggered"),
                "graph_backend": trace.get("graph_backend"),
                "graph_cypher_count": trace.get("graph_cypher_count", 0),
                "graph_facts_count": len(trace.get("graph_facts", [])),
                "graph_facts_preview": trace.get("graph_facts", [])[:5],
                "latencies_ms": {
                    "retrieval_ms": trace.get("retrieval_ms", 0.0),
                    "rerank_ms": trace.get("rerank_ms", 0.0),
                    "graph_ms": trace.get("graph_ms", 0.0),
                    "llm_ms": res["latency_ms"]["llm_ms"],
                    "total_ms": res["latency_ms"]["total_ms"],
                },
                "answer_preview": (res["answer"] or "").replace("\n", " ")[:240],
                "checks": {
                    "graph_ok": graph_ok,
                    "required_ok": req_ok,
                    "any_ok": any_ok,
                    "forbidden_ok": forb_ok,
                    "passed": passed,
                },
            }
            records.append(rec)
            tag = "PASS" if passed else "FAIL"
            print(
                f"  [{tag}] {case['id']} ({case['category']:22s}) | graph={rec['graph_triggered']} "
                f"facts={rec['graph_facts_count']:2d} | graph_ms={rec['latencies_ms']['graph_ms']:.2f} "
                f"total={rec['latencies_ms']['total_ms']:.1f}ms | {case['query']}",
                flush=True,
            )
            if idx < len(TEST_CASES):
                time.sleep(3.5)

    conn.close()

    passed_count = sum(1 for r in records if r["checks"]["passed"])
    print("\n" + "-" * 108)
    print("| ID | Category | Query | Backend | Facts | Graph (ms) | Total (ms) | Result |")
    print("| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: |")
    for r in records:
        res_str = "PASS" if r["checks"]["passed"] else "FAIL"
        print(
            f"| {r['id']} | `{r['category']}` | {r['query'][:42]} | "
            f"`{r['graph_backend']}` | {r['graph_facts_count']} | "
            f"{r['latencies_ms']['graph_ms']:.2f} | {r['latencies_ms']['total_ms']:.1f} | **{res_str}** |"
        )
    print(f"\nOverall GraphRAG Pass Rate: {passed_count}/{len(records)} ({passed_count/len(records)*100:.1f}%)")

    out_path = os.path.join(ROOT_DIR, "scratch", "benchmark_day9_results.json")
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
                "neo4j_status": conn_status,
                "graph_stats": build_res["stats"],
                "grounding_audit": grounding_audit,
                "summary": {
                    "total_cases": len(records),
                    "passed": passed_count,
                    "pass_rate_pct": round((passed_count / len(records)) * 100.0, 1),
                    "grounding_audit_passed": grounding_audit["all_passed"],
                },
                "results": records,
            },
            f,
            indent=2,
        )
    print(f"\n[OK] Full Day 9 benchmark saved to: {out_path}", flush=True)


if __name__ == "__main__":
    main()
