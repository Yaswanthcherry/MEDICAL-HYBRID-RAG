"""
Day 12 Benchmark & Verification Suite:
Track A — Agent Memory, LangGraph Checkpointing, and Human-in-the-Loop Clinical Review.

Tests all 5 Day 12 Medical RAG verification criteria:
1. Context Retention: 4-turn follow-up chain on SYN-001
   ("What is the HbA1c of SYN-001?" -> "Is that value elevated?" ->
    "What was the patient's glucose level?" -> "Compare those two values.")
2. Session Isolation: Separate thread_ids (`medical_session_001` vs `medical_session_002`)
3. Checkpointing & Recovery: Saved MemorySaver checkpoint inspection + resume after interrupt
4. HITL Approval & Rejection: interrupt() pause, unapproved summary blocked (`reviewed_summary==""`),
   Command(resume=approved) unlocks export, Command(resume=rejected) blocks export
5. Security / Patient Access Restriction: Unauthorized cross-patient query (`SYN-002` / `SYN-003`)
   blocked inside `authorized_patient_ids=["SYN-001"]` session, plus FastAPI `/query` + `/review`.

Saves full verification traces to `scratch/benchmark_day12_results.json`.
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
from rag.pipeline import RAGPipeline  # noqa: E402
from retrieval.reranker import CrossEncoderReranker  # noqa: E402
from retrieval.retrieval_config import RetrievalConfig  # noqa: E402
from services.async_rag import create_app  # noqa: E402
from vectorstore.faiss_store import FAISSVectorStore  # noqa: E402


async def verify_fastapi_hitl(pipeline: RAGPipeline) -> Dict[str, Any]:
    api = create_app(pipeline)
    transport = httpx.ASGITransport(app=api)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        q_resp = await client.post(
            "/query",
            json={
                "query": "What is SYN-001's HbA1c?",
                "multi_agent_rag": True,
                "thread_id": "fastapi_hitl_thread",
                "authorized_patient_ids": ["SYN-001"],
                "require_human_review": True,
                "use_cache": False,
            },
        )
        q_data = q_resp.json()
        r_resp = await client.post(
            "/review",
            json={
                "thread_id": "fastapi_hitl_thread",
                "decision": "approved",
                "reviewer": "Dr. API Audit",
                "notes": "Confirmed 6.0% HbA1c.",
            },
        )
        r_data = r_resp.json()
        return {
            "query_status": q_resp.status_code,
            "pending_review": q_data.get("pending_review"),
            "initial_approval_status": q_data.get("approval_status"),
            "review_status": r_resp.status_code,
            "final_approval_status": r_data.get("approval_status"),
            "reviewed_summary_unlocked": "6.0%" in (r_data.get("reviewed_summary") or ""),
            "passed": (
                q_resp.status_code == 200
                and q_data.get("pending_review") is True
                and q_data.get("approval_status") == "pending"
                and r_resp.status_code == 200
                and r_data.get("approval_status") == "approved"
                and "6.0%" in (r_data.get("reviewed_summary") or "")
            ),
        }


def main():
    api_key = os.getenv("GROQ_API_KEY", "")
    if not api_key:
        raise RuntimeError("GROQ_API_KEY is required in .env to run benchmark_day12.py")

    corpus_path = os.path.join(ROOT_DIR, "data", "synthetic_medical_reports.md")

    print("=" * 108)
    print("DAY 12 BENCHMARK — AGENT MEMORY, LANGGRAPH CHECKPOINTING & HUMAN-IN-THE-LOOP REVIEW")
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

        # ── Criterion 1: Context Retention (4-Turn Follow-up Chain) ──────────
        print("-" * 108)
        print("CRITERION 1: CONTEXT RETENTION (4-Turn Follow-up Chain on thread_id='medical_session_001')")
        print("-" * 108, flush=True)
        turns_spec = [
            ("T1", "What is the HbA1c of SYN-001?", ["6.0%"]),
            ("T2", "Is that value elevated?", ["elevated", "above", "5.6%", "4.0"]),
            ("T3", "What was the patient's glucose level?", ["112"]),
            ("T4", "Compare those two values.", ["6.0%", "112"]),
        ]
        turns_out: List[Dict[str, Any]] = []
        for t_id, q_text, expected_any_or_all in turns_spec:
            res = pipeline.run_with_details(
                query=q_text,
                config=cfg,
                chunking_strategy="contextual",
                use_cache=False,
                multi_agent_rag=True,
                thread_id="medical_session_001",
                authorized_patient_ids=["SYN-001"],
                require_human_review=False,
            )
            ans = res["answer"] or ""
            ans_low = ans.lower()
            trace = res["trace"]
            if t_id == "T2":
                content_ok = any(m in ans_low for m in expected_any_or_all) and "syn-001" in ans_low
            else:
                content_ok = all(m.lower() in ans_low for m in expected_any_or_all)
            coref_expected = t_id in ("T2", "T3", "T4")
            coref_ok = (trace.get("coreference_applied") is True) if coref_expected else True
            t_passed = content_ok and coref_ok and trace.get("evidence_sufficient") is True
            turns_out.append({
                "turn": t_id,
                "raw_query": q_text,
                "resolved_query": trace.get("resolved_query"),
                "coreference_applied": trace.get("coreference_applied"),
                "patient_ids": trace.get("patient_ids"),
                "total_ms": res["latency_ms"]["total_ms"],
                "answer_preview": ans.replace("\n", " ")[:220],
                "passed": t_passed,
            })
            print(
                f"  [{'PASS' if t_passed else 'FAIL'}] {t_id} | coref={str(trace.get('coreference_applied')):5s} "
                f"| resolved={str(trace.get('resolved_query'))[:60]} | {res['latency_ms']['total_ms']:.1f}ms",
                flush=True,
            )
            time.sleep(2.0)

        context_retention_passed = all(t["passed"] for t in turns_out)

        # ── Criterion 2: Session Isolation ────────────────────────────────────
        print("\n" + "-" * 108)
        print("CRITERION 2: THREAD SESSION ISOLATION (`medical_session_001` vs `medical_session_002`)")
        print("-" * 108, flush=True)
        iso_res = pipeline.run_with_details(
            query="What was the patient's glucose level?",
            config=cfg,
            chunking_strategy="contextual",
            use_cache=False,
            multi_agent_rag=True,
            thread_id="medical_session_002",
            require_human_review=False,
        )
        iso_trace = iso_res["trace"]
        sess1_snap = pipeline.multi_agent.memory.get_thread_snapshot("medical_session_001")
        sess2_snap = pipeline.multi_agent.memory.get_thread_snapshot("medical_session_002")
        session_isolation = {
            "session_2_coref_applied": iso_trace.get("coreference_applied"),
            "session_2_inherited_patients": iso_trace.get("patient_ids"),
            "session_1_turns": sess1_snap["turn_count"],
            "session_2_turns": sess2_snap["turn_count"],
            "no_syn001_leak_into_session_2": (
                iso_trace.get("coreference_applied") is False
                and "SYN-001" not in iso_trace.get("patient_ids", [])
                and "SYN-001" not in sess2_snap.get("active_patient_ids", [])
            ),
        }
        session_isolation["passed"] = session_isolation["no_syn001_leak_into_session_2"]
        print(f"  Isolation Check: passed={session_isolation['passed']} -> {session_isolation}", flush=True)

        # ── Criterion 3 & 4: Checkpointing, Recovery & HITL Approve/Reject ────
        print("\n" + "-" * 108)
        print("CRITERIA 3 & 4: LANGGRAPH CHECKPOINTING & HITL APPROVAL / REJECTION")
        print("-" * 108, flush=True)
        ckpt_sess1 = pipeline.multi_agent.get_checkpoint_state("medical_session_001")

        # HITL Approve flow
        hitl_app_start = pipeline.run_with_details(
            query="What is SYN-002's LVEF?",
            config=cfg,
            chunking_strategy="contextual",
            use_cache=False,
            multi_agent_rag=True,
            thread_id="hitl_approve_thread",
            authorized_patient_ids=["SYN-002"],
            require_human_review=True,
        )
        ckpt_app_paused = pipeline.multi_agent.get_checkpoint_state("hitl_approve_thread")
        time.sleep(1.5)
        hitl_app_resumed = pipeline.resume_review(
            thread_id="hitl_approve_thread",
            decision="approved",
            reviewer="Dr. Cardiologist",
            notes="Verified 58% LVEF from Echocardiogram.",
        )

        # HITL Reject flow
        hitl_rej_start = pipeline.run_with_details(
            query="What is SYN-002's LVEF?",
            config=cfg,
            chunking_strategy="contextual",
            use_cache=False,
            multi_agent_rag=True,
            thread_id="hitl_reject_thread",
            authorized_patient_ids=["SYN-002"],
            require_human_review=True,
        )
        hitl_rej_resumed = pipeline.resume_review(
            thread_id="hitl_reject_thread",
            decision="rejected",
            reviewer="Dr. QA Reviewer",
            notes="Hold export for full diastolic workup.",
        )

        checkpoint_recovery_passed = bool(
            ckpt_sess1["has_checkpoint"]
            and ckpt_sess1["message_count"] >= 8
            and ckpt_app_paused["has_checkpoint"]
            and ckpt_app_paused["interrupt_pending"] is True
            and "human_review" in ckpt_app_paused["next_nodes"]
            and hitl_app_resumed["checkpoint"]["interrupt_pending"] is False
        )

        hitl_passed = bool(
            hitl_app_start["pending_review"] is True
            and hitl_app_start["approval_status"] == "pending"
            and hitl_app_start["reviewed_summary"] == ""
            and hitl_app_resumed["approval_status"] == "approved"
            and "58%" in hitl_app_resumed["reviewed_summary"]
            and hitl_rej_start["pending_review"] is True
            and hitl_rej_start["reviewed_summary"] == ""
            and hitl_rej_resumed["approval_status"] == "rejected"
            and hitl_rej_resumed["reviewed_summary"] == ""
            and "rejected" in hitl_rej_resumed["final_answer"].lower()
        )
        print(
            f"  [{'PASS' if checkpoint_recovery_passed else 'FAIL'}] Checkpointing & Recovery: "
            f"sess1_msgs={ckpt_sess1['message_count']} | paused_next={ckpt_app_paused['next_nodes']}",
            flush=True,
        )
        print(
            f"  [{'PASS' if hitl_passed else 'FAIL'}] HITL Approve & Reject: "
            f"approve_status={hitl_app_resumed['approval_status']} (export_len={len(hitl_app_resumed['reviewed_summary'])}) | "
            f"reject_status={hitl_rej_resumed['approval_status']} (export_len={len(hitl_rej_resumed['reviewed_summary'])})",
            flush=True,
        )

        # ── FastAPI Async HITL Round-Trip Check ───────────────────────────────
        time.sleep(2.0)
        fastapi_hitl = asyncio.run(verify_fastapi_hitl(pipeline))
        print(
            f"  [{'PASS' if fastapi_hitl['passed'] else 'FAIL'}] FastAPI /query + /review HITL: {fastapi_hitl}",
            flush=True,
        )

        # ── Criterion 5: Security / Patient Access Restriction ────────────────
        print("\n" + "-" * 108)
        print("CRITERION 5: PATIENT ACCESS RESTRICTION (Unauthorized Cross-Patient Block)")
        print("-" * 108, flush=True)
        sec_single = pipeline.run_with_details(
            query="What is SYN-002's LVEF?",
            config=cfg,
            chunking_strategy="contextual",
            use_cache=False,
            multi_agent_rag=True,
            thread_id="medical_session_001",
            authorized_patient_ids=["SYN-001"],
            require_human_review=False,
        )
        sec_multi = pipeline.run_with_details(
            query="Compare SYN-001 and SYN-003 findings.",
            config=cfg,
            chunking_strategy="contextual",
            use_cache=False,
            multi_agent_rag=True,
            thread_id="medical_session_001",
            authorized_patient_ids=["SYN-001"],
            require_human_review=False,
        )
        security_checks = {
            "single_cross_patient_denied": sec_single["trace"].get("access_denied") is True,
            "single_zero_chunks_leaked": len(sec_single["sources"]) == 0,
            "single_no_58pct_leaked": "58%" not in sec_single["answer"],
            "multi_cross_patient_denied": sec_multi["trace"].get("access_denied") is True,
            "multi_zero_chunks_leaked": len(sec_multi["sources"]) == 0,
            "passed": (
                sec_single["trace"].get("access_denied") is True
                and len(sec_single["sources"]) == 0
                and "58%" not in sec_single["answer"]
                and sec_multi["trace"].get("access_denied") is True
                and len(sec_multi["sources"]) == 0
            ),
        }
        print(f"  [{'PASS' if security_checks['passed'] else 'FAIL'}] Security ACL Checks: {security_checks}", flush=True)

        criteria_summary = [
            {"criterion": "1. Context Retention (4-Turn Follow-up)", "passed": context_retention_passed, "details": f"{sum(t['passed'] for t in turns_out)}/4 turns passed"},
            {"criterion": "2. Session Isolation (thread_id)", "passed": session_isolation["passed"], "details": "Zero SYN-001 leakage into medical_session_002"},
            {"criterion": "3. Checkpointing & Recovery (MemorySaver)", "passed": checkpoint_recovery_passed, "details": f"sess1_msgs={ckpt_sess1['message_count']}, resume OK"},
            {"criterion": "4. HITL Approval & Rejection (interrupt)", "passed": hitl_passed, "details": "pending->approved unlocked; pending->rejected blocked"},
            {"criterion": "5. Patient Access Restriction (Security)", "passed": security_checks["passed"], "details": "SYN-002 & SYN-003 blocked inside SYN-001 session"},
            {"criterion": "6. FastAPI /query + /review HITL", "passed": fastapi_hitl["passed"], "details": "HTTP 200 pause & resume verified"},
        ]

        print("\n" + "=" * 108)
        print("DAY 12 VERIFICATION SUMMARY")
        print("=" * 108)
        print("| Criterion | Status | Verified Details |")
        print("| :--- | :---: | :--- |")
        for c in criteria_summary:
            print(f"| {c['criterion']} | **{'PASS' if c['passed'] else 'FAIL'}** | {c['details']} |")

        passed_cnt = sum(1 for c in criteria_summary if c["passed"])
        print(f"\nOverall Day 12 Verification: {passed_cnt}/{len(criteria_summary)} ({passed_cnt/len(criteria_summary)*100:.1f}%)")

        out_path = os.path.join(ROOT_DIR, "scratch", "benchmark_day12_results.json")
        os.makedirs(os.path.dirname(out_path), exist_ok=True)
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(
                {
                    "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
                    "corpus": os.path.basename(corpus_path),
                    "indexed_chunks": len(chunks),
                    "summary": {
                        "total_criteria": len(criteria_summary),
                        "passed": passed_cnt,
                        "pass_rate_pct": round((passed_cnt / len(criteria_summary)) * 100.0, 1),
                    },
                    "criteria_summary": criteria_summary,
                    "context_retention_turns": turns_out,
                    "session_isolation": session_isolation,
                    "checkpoint_session_1": ckpt_sess1,
                    "hitl_approve": {
                        "paused_status": hitl_app_start["approval_status"],
                        "paused_reviewed_summary": hitl_app_start["reviewed_summary"],
                        "resumed_status": hitl_app_resumed["approval_status"],
                        "resumed_reviewed_summary": hitl_app_resumed["reviewed_summary"][:240],
                    },
                    "hitl_reject": {
                        "paused_status": hitl_rej_start["approval_status"],
                        "paused_reviewed_summary": hitl_rej_start["reviewed_summary"],
                        "resumed_status": hitl_rej_resumed["approval_status"],
                        "resumed_reviewed_summary": hitl_rej_resumed["reviewed_summary"],
                        "resumed_final_answer": hitl_rej_resumed["final_answer"],
                    },
                    "fastapi_hitl": fastapi_hitl,
                    "security_checks": security_checks,
                },
                f,
                indent=2,
            )
        print(f"\n[OK] Full Day 12 results saved to: {out_path}", flush=True)


if __name__ == "__main__":
    main()
