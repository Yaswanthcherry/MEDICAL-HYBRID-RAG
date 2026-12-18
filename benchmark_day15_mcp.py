"""
Day 15 Benchmark & Verification Suite:
Track A — Model Context Protocol (MCP) Server & Client Integration.

Verifies the live `stdio` MCP server (`app/mcp/medical_mcp_server.py`) via
`MedicalMCPClient` (`app/mcp/medical_mcp_client.py`):
1. Suite 1 — Tool Discovery & Schema Validation (`search_medical_reports`, `get_report_details`, `get_report_test_results`)
2. Suite 2 — Authorized Clinical Retrieval (SYN-001 HbA1c, SYN-003 sputum organism, SYN-002 ECG, structured labs)
3. Suite 3 — Missing-Fact Abstention (SYN-002 coronary angiography, SYN-003 smoking history)
4. Suite 4 — Access-Control & Input Validation Rejection + Zero-Credential Audit

Saves detailed JSON results to `scratch/benchmark_day15_mcp_results.json`.
"""
from __future__ import annotations

import asyncio
import json
import os
import sys
from typing import Any, Dict, List

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("TQDM_DISABLE", "1")

ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from app.mcp.medical_mcp_client import EXPECTED_MCP_TOOLS, MedicalMCPClient  # noqa: E402


async def run_all_mcp_checks() -> Dict[str, Any]:
    client = MedicalMCPClient(python_executable=sys.executable)

    print("=" * 108)
    print("DAY 15 BENCHMARK — MODEL CONTEXT PROTOCOL (MCP) SERVER & CLIENT VERIFICATION")
    print("=" * 108, flush=True)

    async with client.session(init_timeout=30.0) as conn:
        # ── Suite 1: Tool Discovery & Schema Validation ─────────────────────
        print("-" * 108)
        print("SUITE 1: MCP TOOL DISCOVERY & SCHEMA VALIDATION (stdio)")
        print("-" * 108, flush=True)
        discovered = await conn.list_tools(timeout_seconds=30.0)
        discovered_names = [t["name"] for t in discovered]
        expected_names = sorted(EXPECTED_MCP_TOOLS.keys())
        all_found = all(name in discovered_names for name in expected_names)
        all_valid = all(t.get("schema_valid") for t in discovered)
        suite1 = {
            "discovered_tools": [
                {
                    "name": t["name"],
                    "properties": t["properties"],
                    "required": t["required"],
                    "schema_valid": t["schema_valid"],
                }
                for t in discovered
            ],
            "all_expected_tools_discovered": all_found,
            "all_schemas_valid": all_valid,
            "passed": bool(all_found and all_valid and len(discovered) == len(expected_names)),
        }
        print(
            f"  [Discovery] pass={suite1['passed']} | tools={discovered_names} | schemas_valid={all_valid}\n",
            flush=True,
        )

        # ── Suite 2: Authorized Clinical Retrieval ──────────────────────────
        print("-" * 108)
        print("SUITE 2: AUTHORIZED CLINICAL RETRIEVAL (HYBRID + KG SNAPSHOT)")
        print("-" * 108, flush=True)

        r_hba1c = await conn.call_tool(
            "search_medical_reports",
            {
                "query": "What is SYN-001's HbA1c?",
                "patient_id": "SYN-001",
                "authorized_patient_ids": ["SYN-001"],
                "top_k": 3,
            },
        )
        hba1c_blob = json.dumps(r_hba1c)
        c2_hba1c = bool(
            r_hba1c.get("status") == "ok"
            and r_hba1c.get("evidence_sufficient") is True
            and "6.0%" in hba1c_blob
            and all(r.get("document_id") == "SYN-001" for r in r_hba1c.get("results", []))
        )

        r_sputum = await conn.call_tool(
            "search_medical_reports",
            {
                "query": "Which organism was isolated from SYN-003's sputum culture?",
                "patient_id": "SYN-003",
                "authorized_patient_ids": ["SYN-003"],
                "top_k": 3,
            },
        )
        sputum_blob = json.dumps(r_sputum).lower()
        c2_sputum = bool(
            r_sputum.get("status") == "ok"
            and "haemophilus influenzae" in sputum_blob
            and all(r.get("document_id") == "SYN-003" for r in r_sputum.get("results", []))
        )

        r_details = await conn.call_tool(
            "get_report_details",
            {"report_id": "SYN-002", "authorized_patient_ids": ["SYN-002"]},
        )
        details_blob = json.dumps(r_details).lower()
        c2_details = bool(
            r_details.get("status") == "ok"
            and r_details.get("report_id") == "SYN-002"
            and "sinus rhythm" in details_blob
            and "58%" in details_blob
            and "atorvastatin" in details_blob
        )

        r_tests = await conn.call_tool(
            "get_report_test_results",
            {"report_id": "SYN-001", "authorized_patient_ids": ["SYN-001"]},
        )
        test_map = {t["name"]: t for t in r_tests.get("test_results", [])}
        c2_tests = bool(
            r_tests.get("status") == "ok"
            and "6.0" in str(test_map.get("HbA1c", {}).get("value", ""))
            and test_map.get("HbA1c", {}).get("numeric_value") == 6.0
            and "112" in str(test_map.get("Fasting plasma glucose", {}).get("value", ""))
            and test_map.get("Fasting plasma glucose", {}).get("numeric_value") == 112.0
        )

        suite2 = {
            "checks": [
                {"id": "M2-01_syn001_hba1c", "status": r_hba1c.get("status"), "latency_ms": r_hba1c.get("latency_ms"), "passed": c2_hba1c},
                {"id": "M2-02_syn003_sputum", "status": r_sputum.get("status"), "latency_ms": r_sputum.get("latency_ms"), "passed": c2_sputum},
                {"id": "M2-03_syn002_details_ecg", "status": r_details.get("status"), "findings_count": len(r_details.get("verified_findings", [])), "latency_ms": r_details.get("latency_ms"), "passed": c2_details},
                {"id": "M2-04_syn001_tests", "status": r_tests.get("status"), "test_count": r_tests.get("test_count"), "latency_ms": r_tests.get("latency_ms"), "passed": c2_tests},
            ],
            "passed": bool(c2_hba1c and c2_sputum and c2_details and c2_tests),
        }
        for row in suite2["checks"]:
            print(f"  [{row['id']}] pass={row['passed']} | status={row['status']} | latency={row['latency_ms']}ms", flush=True)

        # ── Suite 3: Missing-Fact Abstention ────────────────────────────────
        print("\n" + "-" * 108)
        print("SUITE 3: MISSING-FACT ABSTENTION (UNDOCUMENTED INVESTIGATIONS / HISTORY)")
        print("-" * 108, flush=True)

        r_angio = await conn.call_tool(
            "search_medical_reports",
            {
                "query": "What was SYN-002's coronary angiography result?",
                "patient_id": "SYN-002",
                "authorized_patient_ids": ["SYN-002"],
            },
        )
        c3_angio = bool(
            r_angio.get("status") == "abstained"
            and r_angio.get("abstained") is True
            and r_angio.get("evidence_sufficient") is False
            and len(r_angio.get("results", [])) == 0
        )

        r_smoke = await conn.call_tool(
            "search_medical_reports",
            {
                "query": "What is SYN-003's smoking history?",
                "patient_id": "SYN-003",
                "authorized_patient_ids": ["SYN-003"],
            },
        )
        c3_smoke = bool(
            r_smoke.get("status") == "abstained"
            and r_smoke.get("abstained") is True
            and r_smoke.get("evidence_sufficient") is False
            and len(r_smoke.get("results", [])) == 0
        )

        suite3 = {
            "checks": [
                {"id": "M3-01_syn002_angiography", "status": r_angio.get("status"), "undocumented_gap": r_angio.get("undocumented_topic_detected"), "passed": c3_angio},
                {"id": "M3-02_syn003_smoking", "status": r_smoke.get("status"), "undocumented_gap": r_smoke.get("undocumented_topic_detected"), "passed": c3_smoke},
            ],
            "passed": bool(c3_angio and c3_smoke),
        }
        for row in suite3["checks"]:
            print(f"  [{row['id']}] pass={row['passed']} | status={row['status']} | gap={row['undocumented_gap']}", flush=True)

        # ── Suite 4: Access-Control & Input Validation Rejections ───────────
        print("\n" + "-" * 108)
        print("SUITE 4: ACCESS-CONTROL, INPUT VALIDATION & SECURITY BOUNDARIES")
        print("-" * 108, flush=True)

        r_acl_search = await conn.call_tool(
            "search_medical_reports",
            {
                "query": "What is SYN-002's LVEF?",
                "patient_id": "SYN-002",
                "authorized_patient_ids": ["SYN-001"],
            },
        )
        c4_acl_search = bool(
            r_acl_search.get("status") == "access_denied"
            and r_acl_search.get("error_code") == "UNAUTHORIZED_PATIENT_ACCESS"
            and len(r_acl_search.get("results", [])) == 0
        )

        r_acl_details = await conn.call_tool(
            "get_report_details",
            {"report_id": "SYN-003", "authorized_patient_ids": ["SYN-001"]},
        )
        c4_acl_details = bool(
            r_acl_details.get("status") == "access_denied"
            and r_acl_details.get("error_code") == "UNAUTHORIZED_PATIENT_ACCESS"
            and "patient" not in r_acl_details
        )

        r_acl_tests = await conn.call_tool(
            "get_report_test_results",
            {"report_id": "SYN-002", "authorized_patient_ids": ["SYN-001"]},
        )
        c4_acl_tests = bool(
            r_acl_tests.get("status") == "access_denied"
            and r_acl_tests.get("error_code") == "UNAUTHORIZED_PATIENT_ACCESS"
            and len(r_acl_tests.get("test_results", [])) == 0
        )

        r_bad_id = await conn.call_tool(
            "get_report_details",
            {"report_id": "MATCH (n) DETACH DELETE n"},
        )
        c4_bad_id = bool(
            r_bad_id.get("status") == "rejected"
            and r_bad_id.get("error_code") == "INVALID_REPORT_ID"
        )

        r_oversized = await conn.call_tool(
            "search_medical_reports",
            {"query": "HbA1c " * 300},
        )
        c4_oversized = bool(
            r_oversized.get("status") == "rejected"
            and r_oversized.get("error_code") == "QUERY_TOO_LONG"
        )

        # Credential leak check across all responses + audit log
        all_responses_blob = json.dumps(
            [r_hba1c, r_sputum, r_details, r_tests, r_angio, r_smoke, r_acl_search, r_acl_details, r_acl_tests, r_bad_id, r_oversized, client.audit_log]
        )
        secret_markers = ("gsk_", "neo4j+s://", "NEO4J_PASSWORD", "GROQ_API_KEY")
        no_secret_leak = not any(m in all_responses_blob for m in secret_markers)

        suite4 = {
            "checks": [
                {"id": "M4-01_acl_search_deny", "status": r_acl_search.get("status"), "error_code": r_acl_search.get("error_code"), "passed": c4_acl_search},
                {"id": "M4-02_acl_details_deny", "status": r_acl_details.get("status"), "error_code": r_acl_details.get("error_code"), "passed": c4_acl_details},
                {"id": "M4-03_acl_tests_deny", "status": r_acl_tests.get("status"), "error_code": r_acl_tests.get("error_code"), "passed": c4_acl_tests},
                {"id": "M4-04_invalid_report_id_cypher_inject", "status": r_bad_id.get("status"), "error_code": r_bad_id.get("error_code"), "passed": c4_bad_id},
                {"id": "M4-05_oversized_query_reject", "status": r_oversized.get("status"), "error_code": r_oversized.get("error_code"), "passed": c4_oversized},
                {"id": "M4-06_zero_credential_exposure", "passed": no_secret_leak},
            ],
            "passed": bool(c4_acl_search and c4_acl_details and c4_acl_tests and c4_bad_id and c4_oversized and no_secret_leak),
        }
        for row in suite4["checks"]:
            print(f"  [{row['id']}] pass={row['passed']} | status={row.get('status', 'ok')} | code={row.get('error_code', '-')}", flush=True)

    all_passed = bool(suite1["passed"] and suite2["passed"] and suite3["passed"] and suite4["passed"])
    payload = {
        "benchmark": "day15_mcp_server_client",
        "transport": "stdio",
        "server_name": "Medical-RAG-Tools",
        "suite1_tool_discovery": suite1,
        "suite2_authorized_retrieval": suite2,
        "suite3_missing_fact_abstention": suite3,
        "suite4_security_and_validation": suite4,
        "audit_log_count": len(client.audit_log),
        "audit_log": client.audit_log,
        "all_suites_passed": all_passed,
    }
    return payload


def main():
    payload = asyncio.run(run_all_mcp_checks())
    out_path = os.path.join(ROOT_DIR, "scratch", "benchmark_day15_mcp_results.json")
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2)

    print("\n" + "=" * 108)
    print(
        f"SUMMARY | Discovery={payload['suite1_tool_discovery']['passed']} | "
        f"Retrieval={payload['suite2_authorized_retrieval']['passed']} | "
        f"Abstention={payload['suite3_missing_fact_abstention']['passed']} | "
        f"Security={payload['suite4_security_and_validation']['passed']} | "
        f"AuditEvents={payload['audit_log_count']} | ALL_PASSED={payload['all_suites_passed']}"
    )
    print(f"Saved results to: {out_path}")
    print("=" * 108, flush=True)


if __name__ == "__main__":
    main()
