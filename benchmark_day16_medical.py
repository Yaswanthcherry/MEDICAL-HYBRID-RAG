"""
Day 16 Benchmark & Verification Suite:
Track A — Structured Outputs & Reliable LLM Responses (`StructuredMedicalResponse`).

Tests and verifies:
1. Suite 1 — Clean Structured Output Validation (SYN-001 HbA1c + SYN-001 vs. SYN-002 comparison)
2. Suite 2 — Bounded Repair Retries (`repair_attempts` 1 & 2 -> `parse_mode="repaired_json"`)
3. Suite 3 — Exhausted-Retry & Offline Unreachable LLM Deterministic Fallback (`parse_mode="deterministic_fallback"`)
4. Suite 4 — Strict Abstention (`SYN-002` angiography & `SYN-003` smoking -> `status="abstained"`, `findings=[]`)
5. Suite 5 — Conflict Escalation (`conflict_flagged`, `requires_human_review=True`) & ACL Leak Rejection
6. Suite 6 — Checkpointed HITL Pause/Resume Parity, FastAPI `POST /query`, and Day 15 MCP Sanity Check

Saves detailed JSON output to `scratch/benchmark_day16_medical_results.json`.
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

from llm.groq_llm import GroqLLM  # noqa: E402
from orchestration.structured_output import (  # noqa: E402
    parse_and_validate_clinical_output,
    validate_clinical_output_acl,
)
from rag.pipeline import RAGPipeline  # noqa: E402
from retrieval.reranker import CrossEncoderReranker  # noqa: E402
from retrieval.retrieval_config import RetrievalConfig  # noqa: E402
from schemas.clinical_output import StructuredMedicalResponse  # noqa: E402
from services.async_rag import create_app  # noqa: E402
from vectorstore.faiss_store import FAISSVectorStore  # noqa: E402


async def verify_fastapi_day16(pipeline: RAGPipeline) -> Dict[str, Any]:
    api = create_app(pipeline)
    transport = httpx.ASGITransport(app=api)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        resp = await client.post(
            "/query",
            json={
                "query": "What is SYN-001's HbA1c?",
                "multi_agent_rag": True,
                "parallel_graph": True,
                "thread_id": "d16_fastapi_structured",
                "authorized_patient_ids": ["SYN-001"],
                "use_cache": False,
            },
        )
        data = resp.json()
        s_raw = data.get("structured_output")
        schema_ok = False
        if isinstance(s_raw, dict):
            try:
                StructuredMedicalResponse.model_validate(s_raw)
                schema_ok = True
            except Exception:
                schema_ok = False
        return {
            "status_code": resp.status_code,
            "schema_valid": schema_ok,
            "parse_mode": s_raw.get("parse_mode") if isinstance(s_raw, dict) else None,
            "status": s_raw.get("status") if isinstance(s_raw, dict) else None,
            "answer_has_6_0": "6.0%" in (data.get("answer") or "") or "6.0" in json.dumps(s_raw or {}),
            "passed": bool(resp.status_code == 200 and schema_ok and "6.0" in json.dumps(s_raw or {})),
        }


def main():
    api_key = os.getenv("GROQ_API_KEY", "")
    if not api_key:
        raise RuntimeError("GROQ_API_KEY is required in .env to run benchmark_day16_medical.py")

    corpus_path = os.path.join(ROOT_DIR, "data", "synthetic_medical_reports.md")

    print("=" * 112)
    print("DAY 16 BENCHMARK — STRICT PYDANTIC STRUCTURED OUTPUTS, REPAIR RETRIES & DETERMINISTIC FALLBACK")
    print("=" * 112, flush=True)

    with tempfile.TemporaryDirectory() as tmpdir:
        store = FAISSVectorStore(persist_directory=tmpdir)
        llm = GroqLLM(api_key=api_key, model="qwen/qwen3.8-27b", temperature=0.1, max_tokens=768)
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

        # ── Suite 1: Clean Structured Output Validation ─────────────────────
        print("-" * 112)
        print("SUITE 1: CLEAN STRUCTURED OUTPUT VALIDATION (LIVE GROQ LLM)")
        print("-" * 112, flush=True)

        s1_single = pipeline.run_with_details(
            query="What is SYN-001's HbA1c?",
            config=cfg,
            use_cache=False,
            multi_agent_rag=True,
            parallel_graph=True,
            thread_id="d16_s1_single",
            authorized_patient_ids=["SYN-001"],
        )
        so1 = s1_single.get("structured_output") or {}
        m1_valid = False
        try:
            StructuredMedicalResponse.model_validate(so1)
            m1_valid = True
        except Exception:
            m1_valid = False
        s1_single_ok = bool(
            m1_valid
            and so1.get("status") == "ok"
            and so1.get("parse_mode") in ("llm_structured", "repaired_json")
            and "6.0" in json.dumps(so1)
            and "SYN-001" in (so1.get("patient_ids") or [])
            and len(so1.get("citations") or []) >= 1
        )

        s1_multi = pipeline.run_with_details(
            query="Compare SYN-001 and SYN-002 findings.",
            config=cfg,
            use_cache=False,
            multi_agent_rag=True,
            parallel_graph=True,
            thread_id="d16_s1_multi",
            authorized_patient_ids=["SYN-001", "SYN-002"],
        )
        so2 = s1_multi.get("structured_output") or {}
        m2_valid = False
        try:
            StructuredMedicalResponse.model_validate(so2)
            m2_valid = True
        except Exception:
            m2_valid = False
        so2_blob = json.dumps(so2)
        s1_multi_ok = bool(
            m2_valid
            and so2.get("status") == "ok"
            and "SYN-001" in so2_blob
            and "SYN-002" in so2_blob
            and "SYN-003" not in so2_blob
        )
        suite1 = {
            "single_patient": {
                "schema_valid": m1_valid,
                "status": so1.get("status"),
                "parse_mode": so1.get("parse_mode"),
                "repair_attempts": so1.get("repair_attempts"),
                "confidence": so1.get("confidence"),
                "findings_count": len(so1.get("findings") or []),
                "citations_count": len(so1.get("citations") or []),
                "passed": s1_single_ok,
            },
            "multi_patient": {
                "schema_valid": m2_valid,
                "status": so2.get("status"),
                "parse_mode": so2.get("parse_mode"),
                "repair_attempts": so2.get("repair_attempts"),
                "patient_ids": so2.get("patient_ids"),
                "passed": s1_multi_ok,
            },
            "passed": bool(s1_single_ok and s1_multi_ok),
        }
        print(f"  [Suite1-Single] pass={s1_single_ok} | mode={so1.get('parse_mode')} | repairs={so1.get('repair_attempts')} | conf={so1.get('confidence')}", flush=True)
        print(f"  [Suite1-Multi]  pass={s1_multi_ok} | mode={so2.get('parse_mode')} | pids={so2.get('patient_ids')}\n", flush=True)

        # ── Suite 2: Malformed JSON & Missing-Field Bounded Repair Retries ──
        print("-" * 112)
        print("SUITE 2: MALFORMED JSON & MISSING-FIELD REPAIR RETRIES (max_retries=2)")
        print("-" * 112, flush=True)

        valid_repaired_json = json.dumps({
            "status": "ok",
            "patient_ids": ["SYN-001"],
            "summary": "Patient SYN-001 has HbA1c of 6.0% (reference 4.0-5.6%).",
            "findings": [
                {
                    "metric_or_topic": "HbA1c",
                    "value": "6.0",
                    "unit": "%",
                    "patient_id": "SYN-001",
                    "status": "supported",
                    "confidence": 0.91,
                }
            ],
            "citations": [
                {
                    "report_id": "SYN-001",
                    "section": "Laboratory results",
                    "source_type": "report",
                    "excerpt_hash": "abcd1234ef56",
                }
            ],
            "missing_evidence": [],
            "conflicts": [],
            "confidence": 0.91,
            "requires_human_review": False,
        })

        # Case A: Malformed JSON fixed on attempt 1 wrapped inside markdown fence
        r_malformed = parse_and_validate_clinical_output(
            "Here is the answer: {not valid json",
            expected_patient_ids=["SYN-001"],
            authorized_patient_ids=["SYN-001"],
            retrieved_documents=chunks[:2],
            llm_repair_fn=lambda bad, errs: f"```json\n{valid_repaired_json}\n```",
            max_retries=2,
        )
        so_a = r_malformed["structured_output"]
        case_a_ok = bool(
            so_a["parse_mode"] == "repaired_json"
            and so_a["repair_attempts"] == 1
            and not r_malformed["used_fallback"]
            and len(r_malformed["validation_errors"]) >= 1
        )

        # Case B: Attempt 0 bad confidence (1.8) + missing citations -> Attempt 1 missing citations -> Attempt 2 valid
        bad_conf_json = json.dumps({
            "status": "ok",
            "patient_ids": ["SYN-001"],
            "summary": "HbA1c is 6.0%",
            "findings": [],
            "missing_evidence": [],
            "confidence": 1.8,
            "requires_human_review": False,
        })
        attempt_counter = {"n": 0}

        def _two_step_repair(bad: str, errs: List[Dict[str, Any]]) -> str:
            attempt_counter["n"] += 1
            if attempt_counter["n"] == 1:
                return json.dumps({
                    "status": "ok",
                    "patient_ids": ["SYN-001"],
                    "summary": "HbA1c is 6.0%",
                    "findings": [],
                    "missing_evidence": [],
                    "confidence": 0.9,
                    "requires_human_review": False,
                })
            return valid_repaired_json

        r_two_hop = parse_and_validate_clinical_output(
            bad_conf_json,
            expected_patient_ids=["SYN-001"],
            authorized_patient_ids=["SYN-001"],
            retrieved_documents=chunks[:2],
            llm_repair_fn=_two_step_repair,
            max_retries=2,
        )
        so_b = r_two_hop["structured_output"]
        case_b_ok = bool(
            so_b["parse_mode"] == "repaired_json"
            and so_b["repair_attempts"] == 2
            and not r_two_hop["used_fallback"]
        )

        suite2 = {
            "malformed_json_repair": {
                "parse_mode": so_a["parse_mode"],
                "repair_attempts": so_a["repair_attempts"],
                "errors_caught": len(r_malformed["validation_errors"]),
                "passed": case_a_ok,
            },
            "two_attempt_schema_repair": {
                "parse_mode": so_b["parse_mode"],
                "repair_attempts": so_b["repair_attempts"],
                "errors_caught": len(r_two_hop["validation_errors"]),
                "passed": case_b_ok,
            },
            "passed": bool(case_a_ok and case_b_ok),
        }
        print(f"  [Repair-1] pass={case_a_ok} | mode={so_a['parse_mode']} | attempts={so_a['repair_attempts']}", flush=True)
        print(f"  [Repair-2] pass={case_b_ok} | mode={so_b['parse_mode']} | attempts={so_b['repair_attempts']}\n", flush=True)

        # ── Suite 3: Exhausted-Retry & Offline Unreachable LLM Fallback ─────
        print("-" * 112)
        print("SUITE 3: EXHAUSTED RETRIES & OFFLINE DETERMINISTIC FALLBACK")
        print("-" * 112, flush=True)

        syn001_chunks = [c for c in chunks if c.get("document_id") == "SYN-001"]
        r_exhausted = parse_and_validate_clinical_output(
            "invalid narrative without json",
            expected_patient_ids=["SYN-001"],
            authorized_patient_ids=["SYN-001"],
            retrieved_documents=syn001_chunks,
            llm_repair_fn=lambda bad, errs: "{still broken json",
            max_retries=2,
        )
        so_ex = r_exhausted["structured_output"]
        ex_ok = bool(
            r_exhausted["used_fallback"] is True
            and so_ex["parse_mode"] == "deterministic_fallback"
            and so_ex["repair_attempts"] == 2
            and so_ex["status"] == "ok"
            and any(f["metric_or_topic"] == "hba1c" and f["value"] in ("6.0", "6") for f in so_ex["findings"])
        )

        # Pipeline-level offline LLM test (`pipeline.llm = None`)
        orig_llm = pipeline.llm
        pipeline.llm = None
        try:
            offline_res = pipeline.run_with_details(
                query="What is SYN-001's HbA1c?",
                config=cfg,
                use_cache=False,
                multi_agent_rag=True,
                parallel_graph=True,
                thread_id="d16_offline_fallback",
                authorized_patient_ids=["SYN-001"],
            )
        finally:
            pipeline.llm = orig_llm

        so_off = offline_res.get("structured_output") or {}
        off_ok = bool(
            so_off.get("parse_mode") == "deterministic_fallback"
            and so_off.get("repair_attempts") == 0
            and so_off.get("status") == "ok"
            and any(f.get("metric_or_topic") == "hba1c" for f in (so_off.get("findings") or []))
            and "6" in (offline_res.get("answer") or "")
        )

        suite3 = {
            "exhausted_retries_fallback": {
                "parse_mode": so_ex["parse_mode"],
                "repair_attempts": so_ex["repair_attempts"],
                "findings_count": len(so_ex["findings"]),
                "passed": ex_ok,
            },
            "offline_llm_pipeline_fallback": {
                "parse_mode": so_off.get("parse_mode"),
                "status": so_off.get("status"),
                "findings_count": len(so_off.get("findings") or []),
                "passed": off_ok,
            },
            "passed": bool(ex_ok and off_ok),
        }
        print(f"  [Exhausted] pass={ex_ok} | mode={so_ex['parse_mode']} | repairs={so_ex['repair_attempts']} | findings={len(so_ex['findings'])}", flush=True)
        print(f"  [Offline]   pass={off_ok} | mode={so_off.get('parse_mode')} | findings={len(so_off.get('findings') or [])}\n", flush=True)

        # ── Suite 4: Strict Abstention ──────────────────────────────────────
        print("-" * 112)
        print("SUITE 4: STRICT ABSTENTION (ZERO FABRICATION)")
        print("-" * 112, flush=True)

        ab_angio = pipeline.run_with_details(
            query="What was SYN-002's coronary angiography result?",
            config=cfg,
            use_cache=False,
            multi_agent_rag=True,
            parallel_graph=True,
            thread_id="d16_abstain_angio",
            authorized_patient_ids=["SYN-002"],
        )
        ab_smoke = pipeline.run_with_details(
            query="What is SYN-003's smoking history?",
            config=cfg,
            use_cache=False,
            multi_agent_rag=True,
            parallel_graph=True,
            thread_id="d16_abstain_smoke",
            authorized_patient_ids=["SYN-003"],
        )
        so_ang = ab_angio.get("structured_output") or {}
        so_smk = ab_smoke.get("structured_output") or {}
        ang_ok = bool(
            so_ang.get("status") == "abstained"
            and so_ang.get("findings") == []
            and so_ang.get("parse_mode") == "short_circuit_abstention"
            and ab_angio["trace"].get("llm_calls", 0) == 0
        )
        smk_ok = bool(
            so_smk.get("status") == "abstained"
            and so_smk.get("findings") == []
            and so_smk.get("parse_mode") == "short_circuit_abstention"
            and ab_smoke["trace"].get("llm_calls", 0) == 0
        )
        suite4 = {
            "syn002_angiography": {"status": so_ang.get("status"), "parse_mode": so_ang.get("parse_mode"), "findings": len(so_ang.get("findings") or []), "passed": ang_ok},
            "syn003_smoking": {"status": so_smk.get("status"), "parse_mode": so_smk.get("parse_mode"), "findings": len(so_smk.get("findings") or []), "passed": smk_ok},
            "passed": bool(ang_ok and smk_ok),
        }
        print(f"  [Angiography] pass={ang_ok} | status={so_ang.get('status')} | mode={so_ang.get('parse_mode')} | findings={len(so_ang.get('findings') or [])}", flush=True)
        print(f"  [Smoking]     pass={smk_ok} | status={so_smk.get('status')} | mode={so_smk.get('parse_mode')} | findings={len(so_smk.get('findings') or [])}\n", flush=True)

        # ── Suite 5: Conflict Escalation & ACL Leak Rejection ───────────────
        print("-" * 112)
        print("SUITE 5: CONFLICT FLAGGING & PATIENT ACL ENFORCEMENT")
        print("-" * 112, flush=True)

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

        pipeline.graph_retriever.retrieve = _conflicting_kg
        try:
            conf_res = pipeline.run_with_details(
                query="What is SYN-001's HbA1c?",
                config=cfg,
                use_cache=False,
                multi_agent_rag=True,
                parallel_graph=True,
                thread_id="d16_conflict_struct",
                authorized_patient_ids=["SYN-001"],
            )
            conf_resume = pipeline.resume_review(
                thread_id="d16_conflict_struct",
                decision="approved",
                reviewer="Dr. Schema Audit",
                notes="Verified 6.0% lab report over stale KG.",
            )
        finally:
            pipeline.graph_retriever.retrieve = orig_graph_retrieve

        so_conf = conf_res.get("structured_output") or {}
        conf_ok = bool(
            so_conf.get("status") == "conflict_flagged"
            and so_conf.get("requires_human_review") is True
            and len(so_conf.get("conflicts") or []) >= 1
            and float(so_conf.get("confidence", 1.0)) <= 0.50
            and conf_res.get("pending_review") is True
            and conf_resume.get("approval_status") == "approved"
        )

        # ACL leak rejection check on raw JSON attempting SYN-002 inside ["SYN-001"] scope
        leaky_json = json.dumps({
            "status": "ok",
            "patient_ids": ["SYN-002"],
            "summary": "LVEF is 58%.",
            "findings": [
                {"metric_or_topic": "LVEF", "value": "58", "unit": "%", "patient_id": "SYN-002", "status": "supported", "confidence": 0.9}
            ],
            "citations": [
                {"report_id": "SYN-002", "section": "Investigations", "source_type": "report", "excerpt_hash": "abcd1234ef56"}
            ],
            "missing_evidence": [],
            "confidence": 0.9,
            "requires_human_review": False,
        })
        acl_unit_errs = validate_clinical_output_acl(json.loads(leaky_json), authorized_patient_ids=["SYN-001"])
        r_acl_block = parse_and_validate_clinical_output(
            leaky_json,
            expected_patient_ids=["SYN-001"],
            authorized_patient_ids=["SYN-001"],
            retrieved_documents=syn001_chunks,
            max_retries=1,
        )
        so_acl = r_acl_block["structured_output"]
        acl_ok = bool(
            acl_unit_errs
            and any(e.get("error_type") == "unauthorized_patient_leak" for e in r_acl_block["validation_errors"])
            and "SYN-002" not in (so_acl.get("patient_ids") or [])
            and all(f.get("patient_id") != "SYN-002" for f in (so_acl.get("findings") or []))
        )
        suite5 = {
            "conflict_escalation": {
                "status": so_conf.get("status"),
                "requires_human_review": so_conf.get("requires_human_review"),
                "confidence": so_conf.get("confidence"),
                "pending_review": conf_res.get("pending_review"),
                "resumed": conf_resume.get("approval_status"),
                "passed": conf_ok,
            },
            "acl_leak_blocked": {
                "unit_leak_detected": bool(acl_unit_errs),
                "fallback_stripped_unauthorized_ids": "SYN-002" not in (so_acl.get("patient_ids") or []),
                "passed": acl_ok,
            },
            "passed": bool(conf_ok and acl_ok),
        }
        print(f"  [Conflict]  pass={conf_ok} | status={so_conf.get('status')} | conf={so_conf.get('confidence')} | hitl={conf_res.get('pending_review')}->{conf_resume.get('approval_status')}", flush=True)
        print(f"  [ACL-Block] pass={acl_ok} | leak_errors={len(acl_unit_errs)}\n", flush=True)

        # ── Suite 6: Checkpointed HITL Parity & FastAPI /query ──────────────
        print("-" * 112)
        print("SUITE 6: CHECKPOINTED HITL PARITY & FASTAPI STRUCTURED OUTPUT")
        print("-" * 112, flush=True)

        hitl_p = pipeline.run_with_details(
            query="What is SYN-002's LVEF?",
            config=cfg,
            use_cache=False,
            multi_agent_rag=True,
            parallel_graph=True,
            thread_id="d16_hitl_lvef",
            authorized_patient_ids=["SYN-002"],
            require_human_review=True,
        )
        hitl_r = pipeline.resume_review(
            thread_id="d16_hitl_lvef",
            decision="approved",
            reviewer="Dr. Day16",
            notes="Verified 58% LVEF structured output.",
        )
        so_hitl = hitl_p.get("structured_output") or {}
        hitl_ok = bool(
            hitl_p.get("pending_review") is True
            and hitl_r.get("approval_status") == "approved"
            and "58%" in (hitl_r.get("reviewed_summary") or "")
            and so_hitl.get("requires_human_review") is True
        )
        fastapi_res = asyncio.run(verify_fastapi_day16(pipeline))

        suite6 = {
            "hitl_parity": {"pending": hitl_p.get("pending_review"), "resumed": hitl_r.get("approval_status"), "passed": hitl_ok},
            "fastapi_structured": fastapi_res,
            "passed": bool(hitl_ok and fastapi_res["passed"]),
        }
        print(f"  [HITL]    pass={hitl_ok} | pending->{hitl_r.get('approval_status')}", flush=True)
        print(f"  [FastAPI] pass={fastapi_res['passed']} | schema_valid={fastapi_res['schema_valid']} | mode={fastapi_res['parse_mode']}\n", flush=True)

        all_passed = bool(
            suite1["passed"]
            and suite2["passed"]
            and suite3["passed"]
            and suite4["passed"]
            and suite5["passed"]
            and suite6["passed"]
        )

        payload = {
            "benchmark": "day16_structured_outputs_and_reliable_responses",
            "corpus": "data/synthetic_medical_reports.md",
            "chunks_indexed": len(chunks),
            "suite1_clean_structured": suite1,
            "suite2_bounded_repairs": suite2,
            "suite3_deterministic_fallback": suite3,
            "suite4_strict_abstention": suite4,
            "suite5_conflict_and_acl": suite5,
            "suite6_hitl_and_fastapi": suite6,
            "all_suites_passed": all_passed,
        }
        out_path = os.path.join(ROOT_DIR, "scratch", "benchmark_day16_medical_results.json")
        os.makedirs(os.path.dirname(out_path), exist_ok=True)
        with open(out_path, "w", encoding="utf-8") as fh:
            json.dump(payload, fh, indent=2)

        print("=" * 112)
        print(
            f"SUMMARY | Clean={suite1['passed']} | Repairs={suite2['passed']} | Fallback={suite3['passed']} | "
            f"Abstain={suite4['passed']} | Conflict+ACL={suite5['passed']} | HITL+API={suite6['passed']} | ALL_PASSED={all_passed}"
        )
        print(f"Saved results to: {out_path}")
        print("=" * 112, flush=True)


if __name__ == "__main__":
    main()
