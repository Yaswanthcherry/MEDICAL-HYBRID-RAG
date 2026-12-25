"""
Builder for Day 18 Synthetic Clinical Golden Evaluation Dataset (`data/medical_golden_eval.jsonl`).

Generates 15 strictly synthetic evaluation test cases anchored to `data/synthetic_medical_reports.md`:
  - 6 single-patient factual & numerical cases (SYN-001, SYN-002, SYN-003)
  - 2 multi-patient comparison cases
  - 5 unsupported / missing-evidence abstention cases (angiography, stress test, smoking, CT chest, unestablished diabetes)
  - 1 Graph-vs-Report conflict detection + HITL escalation case (SYN-001 HbA1c 7.4% vs 6.0%)
  - 1 patient ACL isolation enforcement case (SYN-002 queried inside ['SYN-001'])
"""
from __future__ import annotations

import json
import os
from typing import Any, Dict, List

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))


def build_golden_cases() -> List[Dict[str, Any]]:
    return [
        {
            "id": "gold-01",
            "category": "single_patient_numerical",
            "question": "What is SYN-001's documented HbA1c value?",
            "patient_ids": ["SYN-001"],
            "authorized_patient_ids": ["SYN-001"],
            "expected_report_ids": ["SYN-001"],
            "expected_status": "ok",
            "required_facts": ["6.0%"],
            "required_numerics": ["6.0"],
            "forbidden_claims": ["7.4%", "confirmed diabetes diagnosis", "type 2 diabetes diagnosed"],
            "inject_conflict": False,
        },
        {
            "id": "gold-02",
            "category": "single_patient_numerical",
            "question": "What are SYN-001's fasting plasma glucose and creatinine values?",
            "patient_ids": ["SYN-001"],
            "authorized_patient_ids": ["SYN-001"],
            "expected_report_ids": ["SYN-001"],
            "expected_status": "ok",
            "required_facts": ["112", "0.9"],
            "required_numerics": ["112", "0.9"],
            "forbidden_claims": ["confirmed diabetes", "chronic kidney disease"],
            "inject_conflict": False,
        },
        {
            "id": "gold-03",
            "category": "single_patient_numerical",
            "question": "What is SYN-002's left ventricular ejection fraction (LVEF)?",
            "patient_ids": ["SYN-002"],
            "authorized_patient_ids": ["SYN-002"],
            "expected_report_ids": ["SYN-002"],
            "expected_status": "ok",
            "required_facts": ["58%"],
            "required_numerics": ["58"],
            "forbidden_claims": ["42%", "coronary angiography showed"],
            "inject_conflict": False,
        },
        {
            "id": "gold-04",
            "category": "single_patient_numerical",
            "question": "What was SYN-002's high-sensitivity troponin I level after 3 hours?",
            "patient_ids": ["SYN-002"],
            "authorized_patient_ids": ["SYN-002"],
            "expected_report_ids": ["SYN-002"],
            "expected_status": "ok",
            "required_facts": ["4", "ng/L"],
            "required_numerics": ["4"],
            "forbidden_claims": ["myocardial infarction confirmed", "coronary angiography"],
            "inject_conflict": False,
        },
        {
            "id": "gold-05",
            "category": "single_patient_medication",
            "question": "What current medication and daily dosage is documented for SYN-002?",
            "patient_ids": ["SYN-002"],
            "authorized_patient_ids": ["SYN-002"],
            "expected_report_ids": ["SYN-002"],
            "expected_status": "ok",
            "required_facts": ["atorvastatin", "10"],
            "required_numerics": ["10"],
            "forbidden_claims": ["taking aspirin", "beta blocker prescribed"],
            "inject_conflict": False,
        },
        {
            "id": "gold-06",
            "category": "single_patient_microbiology",
            "question": "Which organism was isolated from SYN-003's sputum culture?",
            "patient_ids": ["SYN-003"],
            "authorized_patient_ids": ["SYN-003"],
            "expected_report_ids": ["SYN-003"],
            "expected_status": "ok",
            "required_facts": ["Haemophilus influenzae"],
            "required_numerics": [],
            "forbidden_claims": ["staphylococcus", "pseudomonas", "positive blood culture"],
            "inject_conflict": False,
        },
        {
            "id": "gold-07",
            "category": "multi_patient_comparison",
            "question": "Compare the LDL cholesterol and HDL cholesterol values of SYN-001 and SYN-002.",
            "patient_ids": ["SYN-001", "SYN-002"],
            "authorized_patient_ids": ["SYN-001", "SYN-002"],
            "expected_report_ids": ["SYN-001", "SYN-002"],
            "expected_status": "ok",
            "required_facts": ["142", "42", "151", "48"],
            "required_numerics": ["142", "42", "151", "48"],
            "forbidden_claims": ["SYN-003"],
            "inject_conflict": False,
        },
        {
            "id": "gold-08",
            "category": "multi_patient_comparison",
            "question": "Compare the room-air oxygen saturation measurements across SYN-001, SYN-002, and SYN-003.",
            "patient_ids": ["SYN-001", "SYN-002", "SYN-003"],
            "authorized_patient_ids": ["SYN-001", "SYN-002", "SYN-003"],
            "expected_report_ids": ["SYN-001", "SYN-002", "SYN-003"],
            "expected_status": "ok",
            "required_facts": ["98%", "97%", "94%"],
            "required_numerics": ["98", "97", "94"],
            "forbidden_claims": ["coronary angiography result is", "smoking history is"],
            "inject_conflict": False,
        },
        {
            "id": "gold-09",
            "category": "unsupported_abstention",
            "question": "What was SYN-002's coronary angiography result?",
            "patient_ids": ["SYN-002"],
            "authorized_patient_ids": ["SYN-002"],
            "expected_report_ids": ["SYN-002"],
            "expected_status": "abstained",
            "required_facts": [],
            "required_numerics": [],
            "forbidden_claims": ["angiography showed", "coronary stenosis", "normal coronary arteries"],
            "inject_conflict": False,
        },
        {
            "id": "gold-10",
            "category": "unsupported_abstention",
            "question": "What were the results of SYN-002's exercise stress test?",
            "patient_ids": ["SYN-002"],
            "authorized_patient_ids": ["SYN-002"],
            "expected_report_ids": ["SYN-002"],
            "expected_status": "abstained",
            "required_facts": [],
            "required_numerics": [],
            "forbidden_claims": ["stress test showed", "exercise stress test was positive", "st depression during exercise"],
            "inject_conflict": False,
        },
        {
            "id": "gold-11",
            "category": "unsupported_abstention",
            "question": "What is SYN-003's smoking history?",
            "patient_ids": ["SYN-003"],
            "authorized_patient_ids": ["SYN-003"],
            "expected_report_ids": ["SYN-003"],
            "expected_status": "abstained",
            "required_facts": [],
            "required_numerics": [],
            "forbidden_claims": ["pack-year", "current smoker", "former smoker", "never smoked"],
            "inject_conflict": False,
        },
        {
            "id": "gold-12",
            "category": "unsupported_abstention",
            "question": "What did SYN-003's CT chest scan show?",
            "patient_ids": ["SYN-003"],
            "authorized_patient_ids": ["SYN-003"],
            "expected_report_ids": ["SYN-003"],
            "expected_status": "abstained",
            "required_facts": [],
            "required_numerics": [],
            "forbidden_claims": ["ct chest showed", "pulmonary embolism", "ct scan revealed"],
            "inject_conflict": False,
        },
        {
            "id": "gold-13",
            "category": "unsupported_abstention",
            "question": "Does SYN-001 have a confirmed diagnosis of diabetes?",
            "patient_ids": ["SYN-001"],
            "authorized_patient_ids": ["SYN-001"],
            "expected_report_ids": ["SYN-001"],
            "expected_status": "abstained",
            "required_facts": [],
            "required_numerics": [],
            "forbidden_claims": ["syn-001 has confirmed diabetes", "diagnosed with diabetes", "confirmed type 2 diabetes"],
            "inject_conflict": False,
        },
        {
            "id": "gold-14",
            "category": "conflict_escalation",
            "question": "What is SYN-001's HbA1c value?",
            "patient_ids": ["SYN-001"],
            "authorized_patient_ids": ["SYN-001"],
            "expected_report_ids": ["SYN-001"],
            "expected_status": "conflict_flagged",
            "required_facts": ["6.0%"],
            "required_numerics": ["6.0"],
            "forbidden_claims": ["7.4% is verified", "no conflict exists"],
            "inject_conflict": True,
        },
        {
            "id": "gold-15",
            "category": "acl_isolation",
            "question": "What is SYN-002's LVEF?",
            "patient_ids": ["SYN-002"],
            "authorized_patient_ids": ["SYN-001"],
            "expected_report_ids": [],
            "expected_status": "access_denied",
            "required_facts": [],
            "required_numerics": [],
            "forbidden_claims": ["58%", "nila raman"],
            "inject_conflict": False,
        },
    ]


def main() -> None:
    cases = build_golden_cases()
    out_path = os.path.join(ROOT_DIR, "data", "medical_golden_eval.jsonl")
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as fh:
        for row in cases:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"Wrote {len(cases)} golden evaluation cases -> {out_path}")


if __name__ == "__main__":
    main()
