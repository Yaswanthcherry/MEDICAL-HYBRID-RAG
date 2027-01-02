"""
Day 14 Benchmark & Verification Suite:
Multi-Agent Communication & Coordination — Schema-Validated Message Contracts,
Clinical Conflict Detection & Resolution, Partial-Failure Coordination, and HITL/API Parity.

Suites:
1. Contract Validation (`CoordinationLedger` / `validate_envelope`):
   - Valid `AgentMessageEnvelope` accepted
   - Missing required fields, out-of-range confidence, invalid status, and unauthorized `SYN-002` leak rejected
2. Conflict Detection, Resolution & HITL Escalation:
   - Zero false positives across clean corpus chunks
   - Injected Graph (`7.4%`) vs. Report (`6.0%`) HbA1c mismatch on `SYN-001` detected,
     structured report citation (`6.0%`) preferred, confidence downgraded, `coordination_status="conflict_flagged"`,
     auto-escalated to HITL `interrupt()`, and resumed via `Command(resume="approved")`
3. Partial-Failure Coordination:
   - Simulated `Graph` branch exception degrades cleanly to `coordination_status="degraded_partial"`,
     logs `ParallelWorker::graph` (`status="failed"`), preserves `SYN-001`/`SYN-002` isolation,
     and answers accurately via remaining `Dense` + `BM25` branches
4. End-to-End Parity + Checkpointed HITL + FastAPI `/query`:
   - Single-patient (`SYN-001` HbA1c), Multi-patient comparison (`SYN-001` vs `SYN-002`),
     Abstention (`SYN-002` angiography), HITL `interrupt()` / `Command(resume=...)` (`SYN-002` LVEF),
     and FastAPI `/query` response contract check

Saves detailed JSON traces to `scratch/benchmark_day14_results.json`.
"""
from __future__ import annotations

import asyncio
import json
import os
import sys
import tempfile
from typing import Any, Dict, List

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

import httpx
from dotenv import load_dotenv

ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
APP_DIR = os.path.join(ROOT_DIR, "app")
if APP_DIR not in sys.path:
    sys.path.insert(0, APP_DIR)
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

load_dotenv(os.path.join(ROOT_DIR, ".env"))

from llm.groq_llm import GroqLLM  # noqa: E402
from orchestration.conflict_resolver import ConflictResolver  # noqa: E402
from orchestration.contracts import CoordinationLedger, validate_envelope  # noqa: E402
from rag.pipeline import RAGPipeline  # noqa: E402
from retrieval.reranker import CrossEncoderReranker  # noqa: E402
from retrieval.retrieval_config import RetrievalConfig  # noqa: E402
from services.async_rag import create_app  # noqa: E402
from vectorstore.faiss_store import FAISSVectorStore  # noqa: E402


async def verify_fastapi_day14(pipeline: RAGPipeline) -> Dict[str, Any]:
    api = create_app(pipeline)
    transport = httpx.ASGITransport(app=api)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        resp = await client.post(
            "/query",
            json={
                "query": "What is SYN-001's HbA1c?",
                "multi_agent_rag": True,
                "parallel_graph": True,
                "thread_id": "d14_fastapi_parity",
                "authorized_patient_ids": ["SYN-001"],
                "use_cache": False,
            },
        )
        data = resp.json()
        return {
            "status_code": resp.status_code,
            "coordination_status": data.get("coordination_status"),
            "effective_confidence": data.get("effective_confidence"),
            "envelope_count": len(data.get("agent_messages") or []),
            "contract_violations": len(data.get("contract_violations") or []),
            "answer_has_6_0": "6.0%" in (data.get("answer") or ""),
            "passed": (
                resp.status_code == 200
                and data.get("coordination_status") == "complete"
                and len(data.get("agent_messages") or []) >= 4
                and len(data.get("contract_violations") or []) == 0
                and "6.0%" in (data.get("answer") or "")
            ),
        }


def run_suite1_contracts() -> Dict[str, Any]:
    ledger = CoordinationLedger(authorized_patient_ids=["SYN-001"])

    valid_payload = {
        "agent_name": "RetrievalAgent",
        "task_id": "lookup_syn001",
        "status": "ok",
        "result": {"patient_id": "SYN-001", "doc_count": 1},
        "evidence": [
            {
                "document_id": "SYN-001",
                "patient_id": "SYN-001",
                "section": "Laboratory results",
                "relevance_score": 0.94,
                "source_type": "hybrid",
            }
        ],
        "errors": [],
        "confidence": 0.94,
    }
    res_valid = ledger.record(valid_payload)

    missing_field_payload = {
        "agent_name": "AnalysisAgent",
        "status": "ok",
        "result": {},
        "evidence": [],
        "errors": [],
    }
    res_missing = ledger.record(missing_field_payload)

    bad_conf_payload = dict(valid_payload, agent_name="BadConfAgent", confidence=1.45)
    res_bad_conf = ledger.record(bad_conf_payload)

    leak_payload = {
        "agent_name": "LeakyAgent",
        "task_id": "leaky_task",
        "status": "ok",
        "result": {"patient_id": "SYN-002"},
        "evidence": [
            {
                "document_id": "SYN-002",
                "patient_id": "SYN-002",
                "section": "Investigations",
                "relevance_score": 0.88,
                "source_type": "hybrid",
            }
        ],
        "errors": [],
        "confidence": 0.88,
    }
    res_leak = ledger.record(leak_payload)

    _, neg_conf_viols = validate_envelope(dict(valid_payload, confidence=-0.1))

    checks = {
        "valid_accepted": bool(res_valid["valid"] and not res_valid["violations"]),
        "missing_fields_rejected": bool(
            not res_missing["valid"]
            and any(v["violation_type"] == "missing_required_fields" for v in res_missing["violations"])
        ),
        "out_of_range_confidence_rejected": bool(
            not res_bad_conf["valid"]
            and any(v["violation_type"] == "schema_validation_error" for v in res_bad_conf["violations"])
            and len(neg_conf_viols) == 1
        ),
        "unauthorized_patient_leak_rejected": bool(
            not res_leak["valid"]
            and any(v["violation_type"] == "unauthorized_patient_leak" for v in res_leak["violations"])
        ),
        "ledger_envelopes_kept": len(ledger.envelopes),
        "ledger_violations_logged": len(ledger.violations),
    }
    checks["passed"] = all(
        checks[k]
        for k in (
            "valid_accepted",
            "missing_fields_rejected",
            "out_of_range_confidence_rejected",
            "unauthorized_patient_leak_rejected",
        )
    )
    return checks


def main():
    api_key = os.getenv("GROQ_API_KEY", "")
    if not api_key:
        raise RuntimeError("GROQ_API_KEY is required in .env to run benchmark_day14.py")

    corpus_path = os.path.join(ROOT_DIR, "data", "synthetic_medical_reports.md")

    print("=" * 112)
    print("DAY 14 BENCHMARK — STRUCTURED AGENT CONTRACTS, CONFLICT RESOLUTION & PARTIAL-FAILURE COORDINATION")
    print("=" * 112, flush=True)

    # ── Suite 1: Contract Validation ────────────────────────────────────────
    print("-" * 112)
    print("SUITE 1: STRUCTURED AGENT MESSAGE CONTRACTS & LEDGER VALIDATION")
    print("-" * 112, flush=True)
    suite1 = run_suite1_contracts()
    print(f"  [Contracts] pass={suite1['passed']} | details={suite1}\n", flush=True)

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

        # Clean baseline conflict sanity check across all corpus chunks
        clean_conflict_check = ConflictResolver().detect_and_resolve(chunks, base_confidence=0.95)
        no_false_positives = not clean_conflict_check["has_conflicts"]
        print(
            f"[OK] Indexed {len(chunks)} chunks | Baseline clean-corpus conflicts={len(clean_conflict_check['conflicts_detected'])} "
            f"(no_false_positives={no_false_positives})\n",
            flush=True,
        )

        # ── Suite 2: Injected Biomarker Conflict Detection & HITL Escalation ─
        print("-" * 112)
        print("SUITE 2: CONFLICT DETECTION, GROUNDED PRECEDENCE & HITL ESCALATION")
        print("-" * 112, flush=True)

        orig_graph_retrieve = pipeline.graph_retriever.retrieve

        def _conflicting_graph_retrieve(*args, **kwargs):
            return {
                "triggered": True,
                "backend": "json_snapshot",
                "intent": {"entities": ["SYN-001"]},
                "triples": [{"subject": "SYN-001", "predicate": "CONTAINS_TEST", "object": "HbA1c 7.4 %"}],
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
                "latency_ms": 1.2,
            }

        pipeline.graph_retriever.retrieve = _conflicting_graph_retrieve
        try:
            conflict_res = pipeline.run_with_details(
                query="What is SYN-001's HbA1c?",
                config=cfg,
                use_cache=False,
                multi_agent_rag=True,
                parallel_graph=True,
                thread_id="d14_conflict_hitl",
                authorized_patient_ids=["SYN-001"],
                require_human_review=False,  # Should auto-escalate because of detected conflict!
            )
            resumed_conflict = pipeline.resume_review(
                thread_id="d14_conflict_hitl",
                decision="approved",
                reviewer="Dr. Conflict Audit",
                notes="Confirmed structured lab report value 6.0% over stale KG 7.4%.",
            )
        finally:
            pipeline.graph_retriever.retrieve = orig_graph_retrieve

        c_tr = conflict_res["trace"]
        c_list = conflict_res.get("conflicts_detected") or []
        c_passed = bool(
            no_false_positives
            and len(c_list) >= 1
            and c_list[0].get("metric") == "hba1c"
            and c_list[0].get("preferred_claim", {}).get("value", "").startswith("6")
            and c_tr.get("coordination_status") == "conflict_flagged"
            and float(conflict_res.get("effective_confidence", 1.0)) < 0.80
            and conflict_res.get("pending_review") is True
            and resumed_conflict.get("approval_status") == "approved"
            and "6.0%" in (resumed_conflict.get("reviewed_summary") or "")
        )
        suite2 = {
            "no_baseline_false_positives": no_false_positives,
            "conflicts_detected": len(c_list),
            "preferred_value": c_list[0].get("preferred_claim", {}).get("value") if c_list else None,
            "coordination_status": c_tr.get("coordination_status"),
            "effective_confidence": conflict_res.get("effective_confidence"),
            "auto_escalated_hitl": conflict_res.get("pending_review"),
            "resumed_approval_status": resumed_conflict.get("approval_status"),
            "passed": c_passed,
        }
        print(
            f"  [Conflict+HITL] pass={suite2['passed']} | status={suite2['coordination_status']} | "
            f"conf={suite2['effective_confidence']} | preferred={suite2['preferred_value']} | "
            f"auto_hitl={suite2['auto_escalated_hitl']} -> {suite2['resumed_approval_status']}\n",
            flush=True,
        )

        # ── Suite 3: Partial-Failure Coordination ───────────────────────────
        print("-" * 112)
        print("SUITE 3: PARTIAL-FAILURE COORDINATION & PATIENT ISOLATION")
        print("-" * 112, flush=True)

        def _failing_graph_retrieve(*args, **kwargs):
            raise RuntimeError("Simulated Neo4j outage in Graph worker")

        pipeline.graph_retriever.retrieve = _failing_graph_retrieve
        try:
            pf_res = pipeline.run_with_details(
                query="Compare SYN-001 and SYN-002 findings.",
                config=cfg,
                use_cache=False,
                multi_agent_rag=True,
                parallel_graph=True,
                thread_id="d14_partial_failure",
                authorized_patient_ids=["SYN-001", "SYN-002"],
            )
        finally:
            pipeline.graph_retriever.retrieve = orig_graph_retrieve

        pf_tr = pf_res["trace"]
        pf_envs = pf_res.get("agent_messages") or []
        pf_ans = pf_res.get("answer") or ""
        graph_failed_env = any(
            e.get("agent_name") == "ParallelWorker::graph" and e.get("status") == "failed"
            for e in pf_envs
        )
        dense_bm25_ok = (
            any(e.get("agent_name") == "ParallelWorker::dense" and e.get("status") == "ok" for e in pf_envs)
            and any(e.get("agent_name") == "ParallelWorker::bm25" and e.get("status") == "ok" for e in pf_envs)
        )
        isolated = all(
            str(s.get("document_id", "")).upper() != "SYN-003" for s in (pf_res.get("sources") or [])
        ) and "syn-003" not in pf_ans.lower()
        pf_passed = bool(
            pf_tr.get("coordination_status") == "degraded_partial"
            and graph_failed_env
            and dense_bm25_ok
            and isolated
            and "SYN-001" in pf_ans
            and "SYN-002" in pf_ans
            and len(pf_tr.get("contract_violations") or []) == 0
        )
        suite3 = {
            "coordination_status": pf_tr.get("coordination_status"),
            "effective_confidence": pf_res.get("effective_confidence"),
            "graph_envelope_failed": graph_failed_env,
            "dense_bm25_ok": dense_bm25_ok,
            "patient_isolation_preserved": isolated,
            "envelope_count": len(pf_envs),
            "contract_violations": len(pf_tr.get("contract_violations") or []),
            "passed": pf_passed,
        }
        print(
            f"  [PartialFailure] pass={suite3['passed']} | status={suite3['coordination_status']} | "
            f"conf={suite3['effective_confidence']} | envelopes={suite3['envelope_count']} | isolated={isolated}\n",
            flush=True,
        )

        # ── Suite 4: End-to-End Parity + HITL + FastAPI ─────────────────────
        print("-" * 112)
        print("SUITE 4: END-TO-END PARITY, CHECKPOINTED HITL & FASTAPI CONTRACT CHECK")
        print("-" * 112, flush=True)

        e2e_specs = [
            ("E1_single", "What is SYN-001's HbA1c?", ["SYN-001"], False, ["6.0%"], "complete"),
            ("E2_compare", "Compare SYN-001 and SYN-002 findings.", ["SYN-001", "SYN-002"], False, ["SYN-001", "SYN-002"], "complete"),
            ("E3_abstain", "What was SYN-002's angiography result?", ["SYN-002"], True, [], "abstained"),
        ]
        e2e_rows: List[Dict[str, Any]] = []
        for eid, eq, auth_pids, expect_abstain, markers, exp_coord in e2e_specs:
            er = pipeline.run_with_details(
                query=eq,
                config=cfg,
                use_cache=False,
                multi_agent_rag=True,
                parallel_graph=True,
                thread_id=f"d14_{eid}",
                authorized_patient_ids=auth_pids,
            )
            etr = er["trace"]
            ans = er.get("answer") or ""
            low = ans.lower()
            if expect_abstain:
                ans_ok = "insufficient evidence" in low and etr.get("llm_calls", 0) == 0
            else:
                ans_ok = all(m.lower() in low for m in markers)
            envelopes_ok = len(er.get("agent_messages") or []) >= 2 and len(er.get("contract_violations") or []) == 0
            coord_ok = etr.get("coordination_status") == exp_coord
            row_pass = bool(ans_ok and envelopes_ok and coord_ok)
            e2e_rows.append({
                "id": eid,
                "query": eq,
                "coordination_status": etr.get("coordination_status"),
                "effective_confidence": er.get("effective_confidence"),
                "envelope_count": len(er.get("agent_messages") or []),
                "contract_violations": len(er.get("contract_violations") or []),
                "total_ms": etr.get("total_ms"),
                "passed": row_pass,
            })
            print(
                f"  [{eid}] pass={row_pass} | coord={etr.get('coordination_status')} | "
                f"conf={er.get('effective_confidence')} | envelopes={len(er.get('agent_messages') or [])} | "
                f"total={etr.get('total_ms')}ms",
                flush=True,
            )

        # HITL checkpointing & resume verification
        hitl_p = pipeline.run_with_details(
            query="What is SYN-002's LVEF?",
            config=cfg,
            use_cache=False,
            multi_agent_rag=True,
            parallel_graph=True,
            thread_id="d14_hitl_lvef",
            authorized_patient_ids=["SYN-002"],
            require_human_review=True,
        )
        hitl_r = pipeline.resume_review(
            thread_id="d14_hitl_lvef",
            decision="approved",
            reviewer="Dr. Day14",
            notes="Verified 58% LVEF.",
        )
        hitl_ok = bool(
            hitl_p.get("pending_review") is True
            and hitl_p.get("approval_status") == "pending"
            and hitl_r.get("approval_status") == "approved"
            and "58%" in (hitl_r.get("reviewed_summary") or "")
        )
        print(f"  [HITL:SYN-002] pass={hitl_ok} | pending -> {hitl_r.get('approval_status')}", flush=True)

        fastapi_res = asyncio.run(verify_fastapi_day14(pipeline))
        print(
            f"  [FastAPI:/query] pass={fastapi_res['passed']} | coord={fastapi_res['coordination_status']} | "
            f"envelopes={fastapi_res['envelope_count']}",
            flush=True,
        )

        all_passed = bool(
            suite1["passed"]
            and suite2["passed"]
            and suite3["passed"]
            and all(r["passed"] for r in e2e_rows)
            and hitl_ok
            and fastapi_res["passed"]
        )

        payload = {
            "benchmark": "day14_multi_agent_communication_and_coordination",
            "corpus": "data/synthetic_medical_reports.md",
            "chunks_indexed": len(chunks),
            "suite1_contract_validation": suite1,
            "suite2_conflict_resolution_and_hitl": suite2,
            "suite3_partial_failure_coordination": suite3,
            "suite4_e2e_parity": {
                "queries": e2e_rows,
                "hitl_lvef_passed": hitl_ok,
                "fastapi_day14": fastapi_res,
            },
            "all_suites_passed": all_passed,
        }
        out_path = os.path.join(ROOT_DIR, "scratch", "benchmark_day14_results.json")
        os.makedirs(os.path.dirname(out_path), exist_ok=True)
        with open(out_path, "w", encoding="utf-8") as fh:
            json.dump(payload, fh, indent=2)

        print("\n" + "=" * 112)
        print(
            f"SUMMARY | Contracts={suite1['passed']} | Conflict+HITL={suite2['passed']} | "
            f"PartialFailure={suite3['passed']} | E2E={sum(r['passed'] for r in e2e_rows)}/{len(e2e_rows)} | "
            f"HITL={hitl_ok} | FastAPI={fastapi_res['passed']} | ALL_PASSED={all_passed}"
        )
        print(f"Saved results to: {out_path}")
        print("=" * 112, flush=True)


if __name__ == "__main__":
    main()
