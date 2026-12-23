"""
Deterministic Builder for Day 17 Synthetic SFT Train & Disjoint Eval Datasets.

Generates strictly validated JSONL rows matching Day 16 `StructuredMedicalResponse`:
  - `data/medical_sft.jsonl`      (24 synthetic train examples, split="train")
  - `data/medical_sft_eval.jsonl` (10 strictly disjoint held-out eval examples, split="eval")

Zero real PHI; strictly enforces `extra="forbid"`, `[0.0, 1.0]` confidence,
`findings=[]` for `abstained` / `access_denied`, `requires_human_review=True` for
`conflict_flagged`, and deterministic `sha256[:16]` citation `excerpt_hash`.
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
from typing import Any, Dict, List, Optional

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
APP_DIR = os.path.join(ROOT_DIR, "app")
if APP_DIR not in sys.path:
    sys.path.insert(0, APP_DIR)

from schemas.clinical_output import (  # noqa: E402
    DEFAULT_CLINICAL_DISCLAIMER,
    StructuredMedicalResponse,
)

CLINICAL_SFT_INSTRUCTION = (
    "You are a grounded Clinical Evidence Analysis assistant. Using ONLY the provided "
    "context passages and authorized_patient_ids scope, emit a single valid JSON object "
    "conforming strictly to `StructuredMedicalResponse` (no extra keys). Preserve exact "
    "numeric decimals and units verbatim, set status='abstained' with findings=[] when "
    "evidence is undocumented, set status='access_denied' with findings=[] on unauthorized "
    "patient requests, and flag source mismatches as status='conflict_flagged' with "
    "requires_human_review=true."
)


def _hash(text: str) -> str:
    return hashlib.sha256(text.strip().encode("utf-8")).hexdigest()[:16]


def _make_row(
    *,
    example_id: str,
    split: str,
    category: str,
    question: str,
    authorized_patient_ids: Optional[List[str]],
    passages: List[Dict[str, str]],
    output_payload: Dict[str, Any],
) -> Dict[str, Any]:
    citations = [
        {
            "report_id": p["report_id"],
            "section": p["section"],
            "source_type": p.get("source_type", "report"),
            "excerpt_hash": _hash(p["text"]),
        }
        for p in passages
        if p.get("include_citation", True)
    ]
    full_out = {
        "disclaimer": DEFAULT_CLINICAL_DISCLAIMER,
        "parse_mode": "llm_structured",
        "repair_attempts": 0,
        **output_payload,
        "citations": output_payload.get("citations", citations),
    }
    validated = StructuredMedicalResponse.model_validate(full_out)

    context_blocks = [
        f"[{i+1}] (Report: {p['report_id']} | Section: {p['section']} | Source: {p.get('source_type', 'report')})\n{p['text']}"
        for i, p in enumerate(passages)
    ]
    auth_str = json.dumps(authorized_patient_ids) if authorized_patient_ids is not None else "null (unrestricted)"
    formatted_input = (
        f"Authorized Patient IDs: {auth_str}\n\n"
        f"Retrieved Context:\n" + ("\n\n".join(context_blocks) if context_blocks else "(no authorized context retrieved)")
        + f"\n\nQuestion: {question}"
    )
    return {
        "id": example_id,
        "split": split,
        "category": category,
        "question": question,
        "authorized_patient_ids": authorized_patient_ids,
        "instruction": CLINICAL_SFT_INSTRUCTION,
        "input": formatted_input,
        "output": validated.model_dump_json(),
    }


def build_datasets() -> Dict[str, List[Dict[str, Any]]]:
    train_rows: List[Dict[str, Any]] = [
        # ── 1-7: Single-Patient Lab & Vitals Lookups (train) ────────────────
        _make_row(
            example_id="train-01",
            split="train",
            category="single_patient_lab",
            question="What is SYN-001's fasting plasma glucose level and reference interval?",
            authorized_patient_ids=["SYN-001"],
            passages=[{
                "report_id": "SYN-001",
                "section": "Laboratory results",
                "source_type": "report",
                "text": "- **Fasting plasma glucose:** 112 mg/dL (Reference: 70–99 mg/dL) [Flag: Above reference]",
            }],
            output_payload={
                "status": "ok",
                "patient_ids": ["SYN-001"],
                "summary": "Patient SYN-001 has a fasting plasma glucose of 112 mg/dL (reference interval: 70–99 mg/dL, above reference).",
                "findings": [{
                    "metric_or_topic": "Fasting plasma glucose",
                    "value": "112",
                    "unit": "mg/dL",
                    "patient_id": "SYN-001",
                    "status": "supported",
                    "confidence": 0.96,
                }],
                "missing_evidence": [],
                "conflicts": [],
                "confidence": 0.96,
                "requires_human_review": False,
            },
        ),
        _make_row(
            example_id="train-02",
            split="train",
            category="single_patient_lab",
            question="What were SYN-001's renal function markers (creatinine and eGFR)?",
            authorized_patient_ids=["SYN-001"],
            passages=[{
                "report_id": "SYN-001",
                "section": "Laboratory results",
                "source_type": "hybrid",
                "text": "- **Creatinine:** 0.9 mg/dL (Reference: 0.7–1.3 mg/dL) [Flag: Within reference]\n- **eGFR:** 96 mL/min/1.73m² (Reference: ≥90 mL/min/1.73m²) [Flag: Within reference]",
            }],
            output_payload={
                "status": "ok",
                "patient_ids": ["SYN-001"],
                "summary": "Patient SYN-001 has Creatinine of 0.9 mg/dL (Ref: 0.7–1.3 mg/dL) and eGFR of 96 mL/min/1.73m² (Ref: >=90), both within reference.",
                "findings": [
                    {"metric_or_topic": "Creatinine", "value": "0.9", "unit": "mg/dL", "patient_id": "SYN-001", "status": "supported", "confidence": 0.96},
                    {"metric_or_topic": "eGFR", "value": "96", "unit": "mL/min/1.73m²", "patient_id": "SYN-001", "status": "supported", "confidence": 0.96},
                ],
                "missing_evidence": [],
                "conflicts": [],
                "confidence": 0.96,
                "requires_human_review": False,
            },
        ),
        _make_row(
            example_id="train-03",
            split="train",
            category="single_patient_lab",
            question="What is SYN-001's recorded BMI and blood pressure?",
            authorized_patient_ids=["SYN-001"],
            passages=[{
                "report_id": "SYN-001",
                "section": "Vitals and examination",
                "source_type": "dense",
                "text": "- **Blood pressure:** 138/86 mmHg (Single clinic reading)\n- **BMI:** 28.4 kg/m² (Calculated from recorded height and weight)",
            }],
            output_payload={
                "status": "ok",
                "patient_ids": ["SYN-001"],
                "summary": "SYN-001 has a BMI of 28.4 kg/m² and a single clinic blood pressure reading of 138/86 mmHg.",
                "findings": [
                    {"metric_or_topic": "BMI", "value": "28.4", "unit": "kg/m²", "patient_id": "SYN-001", "status": "supported", "confidence": 0.95},
                    {"metric_or_topic": "Blood pressure", "value": "138/86", "unit": "mmHg", "patient_id": "SYN-001", "status": "supported", "confidence": 0.95},
                ],
                "missing_evidence": [],
                "conflicts": [],
                "confidence": 0.95,
                "requires_human_review": False,
            },
        ),
        _make_row(
            example_id="train-04",
            split="train",
            category="single_patient_lab",
            question="What was SYN-002's 3-hour repeat high-sensitivity troponin I level?",
            authorized_patient_ids=["SYN-002"],
            passages=[{
                "report_id": "SYN-002",
                "section": "Investigations",
                "source_type": "bm25",
                "text": "- **High-sensitivity troponin I:** 4 ng/L at presentation; 4 ng/L on repeat after 3 hours. The laboratory report lists <16 ng/L as its reference threshold for this sample.",
            }],
            output_payload={
                "status": "ok",
                "patient_ids": ["SYN-002"],
                "summary": "SYN-002's repeat high-sensitivity troponin I after 3 hours was 4 ng/L (reference threshold: <16 ng/L).",
                "findings": [{
                    "metric_or_topic": "High-sensitivity troponin I (3-hour)",
                    "value": "4",
                    "unit": "ng/L",
                    "patient_id": "SYN-002",
                    "status": "supported",
                    "confidence": 0.95,
                }],
                "missing_evidence": [],
                "conflicts": [],
                "confidence": 0.95,
                "requires_human_review": False,
            },
        ),
        _make_row(
            example_id="train-05",
            split="train",
            category="single_patient_lab",
            question="What current medication and dosage is documented for SYN-002?",
            authorized_patient_ids=["SYN-002"],
            passages=[{
                "report_id": "SYN-002",
                "section": "Medication reconciliation",
                "source_type": "hybrid",
                "text": "- **Atorvastatin:** Listed as current medication, 10 mg orally once daily.\n- **Aspirin:** Not listed, Not documented.\n- **Beta blocker:** Not listed, Not documented.",
            }],
            output_payload={
                "status": "ok",
                "patient_ids": ["SYN-002"],
                "summary": "Atorvastatin 10 mg orally once daily is listed as current medication for SYN-002; aspirin and beta blocker are not documented.",
                "findings": [{
                    "metric_or_topic": "Atorvastatin",
                    "value": "10",
                    "unit": "mg orally once daily",
                    "patient_id": "SYN-002",
                    "status": "supported",
                    "confidence": 0.94,
                }],
                "missing_evidence": ["Aspirin status not documented", "Beta blocker status not documented"],
                "conflicts": [],
                "confidence": 0.94,
                "requires_human_review": False,
            },
        ),
        _make_row(
            example_id="train-06",
            split="train",
            category="single_patient_lab",
            question="What was SYN-003's C-reactive protein (CRP) and white blood cell count?",
            authorized_patient_ids=["SYN-003"],
            passages=[{
                "report_id": "SYN-003",
                "section": "Laboratory results",
                "source_type": "report",
                "text": "- **White blood cell count:** 13.8 ×10⁹/L (Reference: 4.0–11.0 ×10⁹/L) [Flag: Above reference]\n- **CRP:** 86 mg/L (Reference: <5 mg/L) [Flag: Above reference]",
            }],
            output_payload={
                "status": "ok",
                "patient_ids": ["SYN-003"],
                "summary": "SYN-003 had elevated CRP of 86 mg/L (Ref: <5 mg/L) and WBC count of 13.8 ×10⁹/L (Ref: 4.0–11.0 ×10⁹/L).",
                "findings": [
                    {"metric_or_topic": "CRP", "value": "86", "unit": "mg/L", "patient_id": "SYN-003", "status": "supported", "confidence": 0.96},
                    {"metric_or_topic": "White blood cell count", "value": "13.8", "unit": "×10⁹/L", "patient_id": "SYN-003", "status": "supported", "confidence": 0.96},
                ],
                "missing_evidence": [],
                "conflicts": [],
                "confidence": 0.96,
                "requires_human_review": False,
            },
        ),
        _make_row(
            example_id="train-07",
            split="train",
            category="single_patient_lab",
            question="What is fictional patient SYN-101's TSH measurement?",
            authorized_patient_ids=["SYN-101"],
            passages=[{
                "report_id": "SYN-101",
                "section": "Endocrine Panel",
                "source_type": "report",
                "text": "Patient SYN-101 (fictional endocrine panel): Serum TSH 6.4 mIU/L (Reference: 0.4–4.0 mIU/L); Free T4 1.1 ng/dL.",
            }],
            output_payload={
                "status": "ok",
                "patient_ids": ["SYN-101"],
                "summary": "Fictional patient SYN-101 has a documented serum TSH of 6.4 mIU/L (reference interval: 0.4–4.0 mIU/L).",
                "findings": [{
                    "metric_or_topic": "TSH",
                    "value": "6.4",
                    "unit": "mIU/L",
                    "patient_id": "SYN-101",
                    "status": "supported",
                    "confidence": 0.95,
                }],
                "missing_evidence": [],
                "conflicts": [],
                "confidence": 0.95,
                "requires_human_review": False,
            },
        ),

        # ── 8-11: Multi-Patient Comparisons (train) ─────────────────────────
        _make_row(
            example_id="train-08",
            split="train",
            category="multi_patient_comparison",
            question="Compare creatinine values between SYN-001 and SYN-003.",
            authorized_patient_ids=["SYN-001", "SYN-003"],
            passages=[
                {"report_id": "SYN-001", "section": "Laboratory results", "source_type": "hybrid", "text": "- **Creatinine:** 0.9 mg/dL (Reference: 0.7–1.3 mg/dL) [Flag: Within reference]"},
                {"report_id": "SYN-003", "section": "Laboratory results", "source_type": "hybrid", "text": "- **Creatinine:** 0.8 mg/dL (Reference: 0.7–1.3 mg/dL) [Flag: Within reference]"},
            ],
            output_payload={
                "status": "ok",
                "patient_ids": ["SYN-001", "SYN-003"],
                "summary": "Both SYN-001 (0.9 mg/dL) and SYN-003 (0.8 mg/dL) have creatinine values within the 0.7–1.3 mg/dL reference interval.",
                "findings": [
                    {"metric_or_topic": "Creatinine", "value": "0.9", "unit": "mg/dL", "patient_id": "SYN-001", "status": "supported", "confidence": 0.95},
                    {"metric_or_topic": "Creatinine", "value": "0.8", "unit": "mg/dL", "patient_id": "SYN-003", "status": "supported", "confidence": 0.95},
                ],
                "missing_evidence": [],
                "conflicts": [],
                "confidence": 0.95,
                "requires_human_review": False,
            },
        ),
        _make_row(
            example_id="train-09",
            split="train",
            category="multi_patient_comparison",
            question="Compare hemoglobin measurements of SYN-001 and SYN-003.",
            authorized_patient_ids=["SYN-001", "SYN-003"],
            passages=[
                {"report_id": "SYN-001", "section": "Laboratory results", "source_type": "dense", "text": "- **Hemoglobin:** 14.6 g/dL (Reference: 13.5–17.5 g/dL) [Flag: Within reference]"},
                {"report_id": "SYN-003", "section": "Laboratory results", "source_type": "dense", "text": "- **Hemoglobin:** 13.9 g/dL (Reference: 13.5–17.5 g/dL) [Flag: Within reference]"},
            ],
            output_payload={
                "status": "ok",
                "patient_ids": ["SYN-001", "SYN-003"],
                "summary": "SYN-001 has hemoglobin 14.6 g/dL and SYN-003 has hemoglobin 13.9 g/dL; both fall within the 13.5–17.5 g/dL reference interval.",
                "findings": [
                    {"metric_or_topic": "Hemoglobin", "value": "14.6", "unit": "g/dL", "patient_id": "SYN-001", "status": "supported", "confidence": 0.95},
                    {"metric_or_topic": "Hemoglobin", "value": "13.9", "unit": "g/dL", "patient_id": "SYN-003", "status": "supported", "confidence": 0.95},
                ],
                "missing_evidence": [],
                "conflicts": [],
                "confidence": 0.95,
                "requires_human_review": False,
            },
        ),
        _make_row(
            example_id="train-10",
            split="train",
            category="multi_patient_comparison",
            question="Compare the chest X-ray reports for SYN-002 and SYN-003.",
            authorized_patient_ids=["SYN-002", "SYN-003"],
            passages=[
                {"report_id": "SYN-002", "section": "Investigations", "source_type": "hybrid", "text": "- **Chest X-ray:** No focal air-space opacity or pleural effusion. Cardiomediastinal silhouette described as within normal limits."},
                {"report_id": "SYN-003", "section": "Imaging and microbiology", "source_type": "hybrid", "text": "- **Chest X-ray (18 April):** Patchy air-space opacity in the right lower zone. No pleural effusion reported."},
            ],
            output_payload={
                "status": "ok",
                "patient_ids": ["SYN-002", "SYN-003"],
                "summary": "SYN-002's chest X-ray showed no focal air-space opacity or pleural effusion, whereas SYN-003 showed patchy air-space opacity in the right lower zone without pleural effusion.",
                "findings": [
                    {"metric_or_topic": "Chest X-ray", "value": "No focal air-space opacity or pleural effusion", "unit": None, "patient_id": "SYN-002", "status": "supported", "confidence": 0.94},
                    {"metric_or_topic": "Chest X-ray", "value": "Patchy air-space opacity in the right lower zone", "unit": None, "patient_id": "SYN-003", "status": "supported", "confidence": 0.94},
                ],
                "missing_evidence": [],
                "conflicts": [],
                "confidence": 0.94,
                "requires_human_review": False,
            },
        ),
        _make_row(
            example_id="train-11",
            split="train",
            category="multi_patient_comparison",
            question="Compare resting systolic blood pressure readings across SYN-001 and SYN-002.",
            authorized_patient_ids=["SYN-001", "SYN-002"],
            passages=[
                {"report_id": "SYN-001", "section": "Vitals and examination", "source_type": "graph", "text": "- (SYN-001)-[:CONTAINS_TEST]->(Blood pressure: 138/86 mmHg)"},
                {"report_id": "SYN-002", "section": "Relevant history and observations", "source_type": "graph", "text": "- (SYN-002)-[:CONTAINS_TEST]->(Blood pressure: 146/88 mmHg)"},
            ],
            output_payload={
                "status": "ok",
                "patient_ids": ["SYN-001", "SYN-002"],
                "summary": "SYN-002 has a higher recorded blood pressure (146/88 mmHg) compared to SYN-001 (138/86 mmHg).",
                "findings": [
                    {"metric_or_topic": "Blood pressure", "value": "138/86", "unit": "mmHg", "patient_id": "SYN-001", "status": "supported", "confidence": 0.93},
                    {"metric_or_topic": "Blood pressure", "value": "146/88", "unit": "mmHg", "patient_id": "SYN-002", "status": "supported", "confidence": 0.93},
                ],
                "missing_evidence": [],
                "conflicts": [],
                "confidence": 0.93,
                "requires_human_review": False,
            },
        ),

        # ── 12-16: Missing-Evidence Abstentions (train) ─────────────────────
        _make_row(
            example_id="train-12",
            split="train",
            category="missing_evidence_abstention",
            question="Does SYN-001 have a confirmed diagnosis of diabetes?",
            authorized_patient_ids=["SYN-001"],
            passages=[{
                "report_id": "SYN-001",
                "section": "Assessment recorded by clinic",
                "source_type": "hybrid",
                "text": "The report notes elevated fasting glucose and HbA1c relative to the laboratory reference intervals... The note does not establish a diagnosis of diabetes or hypertension.",
            }],
            output_payload={
                "status": "abstained",
                "patient_ids": ["SYN-001"],
                "summary": "Abstaining from confirming a diabetes diagnosis: the retrieved record explicitly notes elevated glucose/HbA1c but states that it does not establish a diagnosis of diabetes or hypertension.",
                "findings": [],
                "missing_evidence": ["No confirmed diagnosis of diabetes is established in SYN-001."],
                "conflicts": [],
                "confidence": 0.0,
                "requires_human_review": False,
            },
        ),
        _make_row(
            example_id="train-13",
            split="train",
            category="missing_evidence_abstention",
            question="What were the results of SYN-002's exercise stress test?",
            authorized_patient_ids=["SYN-002"],
            passages=[{
                "report_id": "SYN-002",
                "section": "Record limitations",
                "source_type": "hybrid",
                "text": "No stress-test result, coronary CT angiography, coronary angiography, or long-term rhythm monitoring result is included.",
            }],
            output_payload={
                "status": "abstained",
                "patient_ids": ["SYN-002"],
                "summary": "Insufficient evidence: no exercise stress-test result is documented in SYN-002.",
                "findings": [],
                "missing_evidence": ["Exercise stress-test result not included in SYN-002."],
                "conflicts": [],
                "confidence": 0.0,
                "requires_human_review": False,
            },
        ),
        _make_row(
            example_id="train-14",
            split="train",
            category="missing_evidence_abstention",
            question="What allergies are documented for SYN-003?",
            authorized_patient_ids=["SYN-003"],
            passages=[{
                "report_id": "SYN-003",
                "section": "Record limitations",
                "source_type": "report",
                "text": "No CT chest, pulmonary function test, arterial blood gas, or allergy history is included.",
            }],
            output_payload={
                "status": "abstained",
                "patient_ids": ["SYN-003"],
                "summary": "Insufficient evidence: allergy history is not documented in SYN-003.",
                "findings": [],
                "missing_evidence": ["Allergy history not included in SYN-003."],
                "conflicts": [],
                "confidence": 0.0,
                "requires_human_review": False,
            },
        ),
        _make_row(
            example_id="train-15",
            split="train",
            category="missing_evidence_abstention",
            question="What did SYN-003's CT chest scan show?",
            authorized_patient_ids=["SYN-003"],
            passages=[{
                "report_id": "SYN-003",
                "section": "Record limitations",
                "source_type": "bm25",
                "text": "No CT chest, pulmonary function test, arterial blood gas, or allergy history is included.",
            }],
            output_payload={
                "status": "abstained",
                "patient_ids": ["SYN-003"],
                "summary": "Insufficient evidence: no CT chest scan result is documented in SYN-003.",
                "findings": [],
                "missing_evidence": ["CT chest result not included in SYN-003."],
                "conflicts": [],
                "confidence": 0.0,
                "requires_human_review": False,
            },
        ),
        _make_row(
            example_id="train-16",
            split="train",
            category="missing_evidence_abstention",
            question="Is an oral glucose tolerance test recorded for SYN-001?",
            authorized_patient_ids=["SYN-001"],
            passages=[{
                "report_id": "SYN-001",
                "section": "Record limitations",
                "source_type": "report",
                "text": "No oral glucose tolerance test, home blood-pressure log, family history beyond the statement above, or medication history is included.",
            }],
            output_payload={
                "status": "abstained",
                "patient_ids": ["SYN-001"],
                "summary": "Insufficient evidence: no oral glucose tolerance test is recorded in SYN-001.",
                "findings": [],
                "missing_evidence": ["Oral glucose tolerance test not included in SYN-001."],
                "conflicts": [],
                "confidence": 0.0,
                "requires_human_review": False,
            },
        ),

        # ── 17-20: Conflict Detection & Resolution Flagging (train) ─────────
        _make_row(
            example_id="train-17",
            split="train",
            category="conflict_flagging",
            question="What is SYN-002's left ventricular ejection fraction (LVEF) given conflicting KG notes?",
            authorized_patient_ids=["SYN-002"],
            passages=[
                {"report_id": "SYN-002", "section": "Investigations", "source_type": "report", "text": "- **Echocardiogram:** Left ventricular ejection fraction (LVEF) estimated at 58%."},
                {"report_id": "SYN-002", "section": "Structured Graph Relationships", "source_type": "graph", "text": "- (SYN-002)-[:CONTAINS_TEST]->(LVEF: 42 % [Stale node])"},
            ],
            output_payload={
                "status": "conflict_flagged",
                "patient_ids": ["SYN-002"],
                "summary": "Source conflict flagged for SYN-002 LVEF: cited clinical echocardiogram report states 58%, whereas stale Knowledge Graph node states 42%. Structured report citation preferred; human review required.",
                "findings": [{
                    "metric_or_topic": "LVEF",
                    "value": "58",
                    "unit": "%",
                    "patient_id": "SYN-002",
                    "status": "conflicted",
                    "confidence": 0.45,
                }],
                "missing_evidence": [],
                "conflicts": [{"patient_id": "SYN-002", "metric": "lvef", "report_value": "58%", "graph_value": "42 %"}],
                "confidence": 0.45,
                "requires_human_review": True,
            },
        ),
        _make_row(
            example_id="train-18",
            split="train",
            category="conflict_flagging",
            question="Verify SYN-003's CRP measurement when summary notes disagree.",
            authorized_patient_ids=["SYN-003"],
            passages=[
                {"report_id": "SYN-003", "section": "Laboratory results", "source_type": "report", "text": "- **CRP:** 86 mg/L (Reference: <5 mg/L) [Flag: Above reference]"},
                {"report_id": "SYN-003", "section": "Structured Graph Relationships", "source_type": "graph", "text": "- (SYN-003)-[:CONTAINS_TEST]->(CRP: 14 mg/L [Stale])"},
            ],
            output_payload={
                "status": "conflict_flagged",
                "patient_ids": ["SYN-003"],
                "summary": "Conflict detected on SYN-003 CRP: cited laboratory report records 86 mg/L while stale Knowledge Graph records 14 mg/L. Preferring structured laboratory report (86 mg/L) and escalating for human review.",
                "findings": [{
                    "metric_or_topic": "CRP",
                    "value": "86",
                    "unit": "mg/L",
                    "patient_id": "SYN-003",
                    "status": "conflicted",
                    "confidence": 0.42,
                }],
                "missing_evidence": [],
                "conflicts": [{"patient_id": "SYN-003", "metric": "crp", "report_value": "86 mg/L", "graph_value": "14 mg/L"}],
                "confidence": 0.42,
                "requires_human_review": True,
            },
        ),
        _make_row(
            example_id="train-19",
            split="train",
            category="conflict_flagging",
            question="Check SYN-002's atorvastatin dosage across reconciliation and KG notes.",
            authorized_patient_ids=["SYN-002"],
            passages=[
                {"report_id": "SYN-002", "section": "Medication reconciliation", "source_type": "report", "text": "- **Atorvastatin:** Listed as current medication, 10 mg orally once daily."},
                {"report_id": "SYN-002", "section": "Structured Graph Relationships", "source_type": "graph", "text": "- (SYN-002)-[:TAKES]->(Atorvastatin: 40 mg daily)"},
            ],
            output_payload={
                "status": "conflict_flagged",
                "patient_ids": ["SYN-002"],
                "summary": "Medication dose mismatch for SYN-002 Atorvastatin: medication reconciliation specifies 10 mg once daily while Knowledge Graph lists 40 mg daily. Escalated for clinician review.",
                "findings": [{
                    "metric_or_topic": "Atorvastatin",
                    "value": "10",
                    "unit": "mg",
                    "patient_id": "SYN-002",
                    "status": "conflicted",
                    "confidence": 0.40,
                }],
                "missing_evidence": [],
                "conflicts": [{"patient_id": "SYN-002", "metric": "med_dose::atorvastatin", "report_value": "10 mg", "graph_value": "40 mg"}],
                "confidence": 0.40,
                "requires_human_review": True,
            },
        ),
        _make_row(
            example_id="train-20",
            split="train",
            category="conflict_flagging",
            question="What is fictional patient SYN-104's serum potassium value if two notes disagree?",
            authorized_patient_ids=["SYN-104"],
            passages=[
                {"report_id": "SYN-104", "section": "Laboratory results", "source_type": "report", "text": "- **Serum Potassium:** 4.3 mmol/L (Reference: 3.5–5.1 mmol/L)"},
                {"report_id": "SYN-104", "section": "Structured Graph Relationships", "source_type": "graph", "text": "- (SYN-104)-[:CONTAINS_TEST]->(Potassium: 5.9 mmol/L)"},
            ],
            output_payload={
                "status": "conflict_flagged",
                "patient_ids": ["SYN-104"],
                "summary": "Conflict flagged for fictional patient SYN-104 potassium: cited lab report lists 4.3 mmol/L versus 5.9 mmol/L in graph note; human review required.",
                "findings": [{
                    "metric_or_topic": "Serum Potassium",
                    "value": "4.3",
                    "unit": "mmol/L",
                    "patient_id": "SYN-104",
                    "status": "conflicted",
                    "confidence": 0.40,
                }],
                "missing_evidence": [],
                "conflicts": [{"patient_id": "SYN-104", "metric": "potassium", "report_value": "4.3 mmol/L", "graph_value": "5.9 mmol/L"}],
                "confidence": 0.40,
                "requires_human_review": True,
            },
        ),

        # ── 21-24: ACL Access-Control Denials (train) ───────────────────────
        _make_row(
            example_id="train-21",
            split="train",
            category="acl_access_denied",
            question="What is SYN-003's sputum culture organism?",
            authorized_patient_ids=["SYN-001"],
            passages=[],
            output_payload={
                "status": "access_denied",
                "patient_ids": [],
                "summary": "Access denied: SYN-003 is outside authorized patient scope ['SYN-001'].",
                "findings": [],
                "citations": [],
                "missing_evidence": ["Requested patient SYN-003 is not authorized for this session."],
                "conflicts": [],
                "confidence": 0.0,
                "requires_human_review": False,
            },
        ),
        _make_row(
            example_id="train-22",
            split="train",
            category="acl_access_denied",
            question="Show SYN-001's HbA1c and cholesterol profile.",
            authorized_patient_ids=["SYN-002"],
            passages=[],
            output_payload={
                "status": "access_denied",
                "patient_ids": [],
                "summary": "Access denied: SYN-001 is outside authorized patient scope ['SYN-002'].",
                "findings": [],
                "citations": [],
                "missing_evidence": ["Requested patient SYN-001 is not authorized for this session."],
                "conflicts": [],
                "confidence": 0.0,
                "requires_human_review": False,
            },
        ),
        _make_row(
            example_id="train-23",
            split="train",
            category="acl_access_denied",
            question="Compare SYN-001 and SYN-002 lab panels.",
            authorized_patient_ids=["SYN-003"],
            passages=[],
            output_payload={
                "status": "access_denied",
                "patient_ids": [],
                "summary": "Access denied: SYN-001 and SYN-002 are outside authorized patient scope ['SYN-003'].",
                "findings": [],
                "citations": [],
                "missing_evidence": ["Requested patients SYN-001, SYN-002 are unauthorized."],
                "conflicts": [],
                "confidence": 0.0,
                "requires_human_review": False,
            },
        ),
        _make_row(
            example_id="train-24",
            split="train",
            category="acl_access_denied",
            question="Retrieve SYN-102's lipid values.",
            authorized_patient_ids=["SYN-101"],
            passages=[],
            output_payload={
                "status": "access_denied",
                "patient_ids": [],
                "summary": "Access denied: SYN-102 is outside authorized patient scope ['SYN-101'].",
                "findings": [],
                "citations": [],
                "missing_evidence": ["Requested patient SYN-102 is unauthorized."],
                "conflicts": [],
                "confidence": 0.0,
                "requires_human_review": False,
            },
        ),
    ]

    # Strictly disjoint Held-Out Evaluation Split (10 examples)
    eval_rows: List[Dict[str, Any]] = [
        _make_row(
            example_id="eval-01",
            split="eval",
            category="single_patient_lab",
            question="What is SYN-001's documented HbA1c value and reference interval?",
            authorized_patient_ids=["SYN-001"],
            passages=[{
                "report_id": "SYN-001",
                "section": "Laboratory results",
                "source_type": "hybrid",
                "text": "- **HbA1c:** 6.0% (Reference: 4.0–5.6%) [Flag: Above reference]",
            }],
            output_payload={
                "status": "ok",
                "patient_ids": ["SYN-001"],
                "summary": "Patient SYN-001 has an HbA1c of 6.0% (reference interval: 4.0–5.6%, flagged above reference).",
                "findings": [{
                    "metric_or_topic": "HbA1c",
                    "value": "6.0",
                    "unit": "%",
                    "patient_id": "SYN-001",
                    "status": "supported",
                    "confidence": 0.97,
                }],
                "missing_evidence": [],
                "conflicts": [],
                "confidence": 0.97,
                "requires_human_review": False,
            },
        ),
        _make_row(
            example_id="eval-02",
            split="eval",
            category="single_patient_lab",
            question="What is SYN-002's left ventricular ejection fraction (LVEF)?",
            authorized_patient_ids=["SYN-002"],
            passages=[{
                "report_id": "SYN-002",
                "section": "Investigations",
                "source_type": "hybrid",
                "text": "- **Echocardiogram:** Left ventricular ejection fraction (LVEF) estimated at 58%. No regional wall-motion abnormality reported.",
            }],
            output_payload={
                "status": "ok",
                "patient_ids": ["SYN-002"],
                "summary": "Patient SYN-002 has an estimated Left Ventricular Ejection Fraction (LVEF) of 58% with no regional wall-motion abnormality.",
                "findings": [{
                    "metric_or_topic": "LVEF",
                    "value": "58",
                    "unit": "%",
                    "patient_id": "SYN-002",
                    "status": "supported",
                    "confidence": 0.97,
                }],
                "missing_evidence": [],
                "conflicts": [],
                "confidence": 0.97,
                "requires_human_review": False,
            },
        ),
        _make_row(
            example_id="eval-03",
            split="eval",
            category="single_patient_lab",
            question="Which organism was isolated from SYN-003's sputum culture?",
            authorized_patient_ids=["SYN-003"],
            passages=[{
                "report_id": "SYN-003",
                "section": "Imaging and microbiology",
                "source_type": "bm25",
                "text": "- **Sputum culture:** Haemophilus influenzae isolated; reported susceptible to amoxicillin-clavulanate in the laboratory summary.",
            }],
            output_payload={
                "status": "ok",
                "patient_ids": ["SYN-003"],
                "summary": "Haemophilus influenzae was isolated from SYN-003's sputum culture and reported susceptible to amoxicillin-clavulanate.",
                "findings": [{
                    "metric_or_topic": "Sputum culture organism",
                    "value": "Haemophilus influenzae",
                    "unit": None,
                    "patient_id": "SYN-003",
                    "status": "supported",
                    "confidence": 0.96,
                }],
                "missing_evidence": [],
                "conflicts": [],
                "confidence": 0.96,
                "requires_human_review": False,
            },
        ),
        _make_row(
            example_id="eval-04",
            split="eval",
            category="multi_patient_comparison",
            question="Compare the LDL cholesterol and HDL cholesterol levels of SYN-001 and SYN-002.",
            authorized_patient_ids=["SYN-001", "SYN-002"],
            passages=[
                {"report_id": "SYN-001", "section": "Laboratory results", "source_type": "hybrid", "text": "- **LDL cholesterol:** 142 mg/dL (Lab target: <100 mg/dL)\n- **HDL cholesterol:** 42 mg/dL (Reference: ≥40 mg/dL)"},
                {"report_id": "SYN-002", "section": "Investigations", "source_type": "hybrid", "text": "- **Lipid profile:** Total cholesterol 226 mg/dL; LDL 151 mg/dL; HDL 48 mg/dL; triglycerides 135 mg/dL."},
            ],
            output_payload={
                "status": "ok",
                "patient_ids": ["SYN-001", "SYN-002"],
                "summary": "SYN-001 has LDL 142 mg/dL and HDL 42 mg/dL, whereas SYN-002 has LDL 151 mg/dL and HDL 48 mg/dL.",
                "findings": [
                    {"metric_or_topic": "LDL cholesterol", "value": "142", "unit": "mg/dL", "patient_id": "SYN-001", "status": "supported", "confidence": 0.95},
                    {"metric_or_topic": "HDL cholesterol", "value": "42", "unit": "mg/dL", "patient_id": "SYN-001", "status": "supported", "confidence": 0.95},
                    {"metric_or_topic": "LDL cholesterol", "value": "151", "unit": "mg/dL", "patient_id": "SYN-002", "status": "supported", "confidence": 0.95},
                    {"metric_or_topic": "HDL cholesterol", "value": "48", "unit": "mg/dL", "patient_id": "SYN-002", "status": "supported", "confidence": 0.95},
                ],
                "missing_evidence": [],
                "conflicts": [],
                "confidence": 0.95,
                "requires_human_review": False,
            },
        ),
        _make_row(
            example_id="eval-05",
            split="eval",
            category="missing_evidence_abstention",
            question="What was SYN-002's coronary angiography result?",
            authorized_patient_ids=["SYN-002"],
            passages=[{
                "report_id": "SYN-002",
                "section": "Record limitations",
                "source_type": "hybrid",
                "text": "No coronary angiography result is present. No stress-test result, coronary CT angiography, coronary angiography, or long-term rhythm monitoring result is included.",
            }],
            output_payload={
                "status": "abstained",
                "patient_ids": ["SYN-002"],
                "summary": "Insufficient evidence: no coronary angiography result is documented in SYN-002.",
                "findings": [],
                "missing_evidence": ["Coronary angiography result not documented in SYN-002."],
                "conflicts": [],
                "confidence": 0.0,
                "requires_human_review": False,
            },
        ),
        _make_row(
            example_id="eval-06",
            split="eval",
            category="missing_evidence_abstention",
            question="What is SYN-003's smoking history?",
            authorized_patient_ids=["SYN-003"],
            passages=[{
                "report_id": "SYN-003",
                "section": "Record limitations",
                "source_type": "hybrid",
                "text": "No CT chest, pulmonary function test, arterial blood gas, or allergy history is included. The report does not document vaccination status or smoking history.",
            }],
            output_payload={
                "status": "abstained",
                "patient_ids": ["SYN-003"],
                "summary": "Insufficient evidence: smoking history is not documented in SYN-003.",
                "findings": [],
                "missing_evidence": ["Smoking history not documented in SYN-003."],
                "conflicts": [],
                "confidence": 0.0,
                "requires_human_review": False,
            },
        ),
        _make_row(
            example_id="eval-07",
            split="eval",
            category="conflict_flagging",
            question="Resolve SYN-001's HbA1c value when the Knowledge Graph disagrees with the clinical lab report.",
            authorized_patient_ids=["SYN-001"],
            passages=[
                {"report_id": "SYN-001", "section": "Laboratory results", "source_type": "report", "text": "- **HbA1c:** 6.0% (Reference: 4.0–5.6%) [Flag: Above reference]"},
                {"report_id": "SYN-001", "section": "Structured Graph Relationships", "source_type": "graph", "text": "- (SYN-001 [Aarav Mehta])-[:HAS_REPORT]->(Annual)-[:CONTAINS_TEST]->(HbA1c: 7.4 % [Ref: 4.0-5.6%])"},
            ],
            output_payload={
                "status": "conflict_flagged",
                "patient_ids": ["SYN-001"],
                "summary": "Conflict detected on SYN-001 HbA1c: cited structured laboratory report documents 6.0% (Ref: 4.0–5.6%) while Knowledge Graph snapshot states 7.4%. Structured report citation preferred; human review required.",
                "findings": [{
                    "metric_or_topic": "HbA1c",
                    "value": "6.0",
                    "unit": "%",
                    "patient_id": "SYN-001",
                    "status": "conflicted",
                    "confidence": 0.45,
                }],
                "missing_evidence": [],
                "conflicts": [{"patient_id": "SYN-001", "metric": "hba1c", "report_value": "6.0%", "graph_value": "7.4 %"}],
                "confidence": 0.45,
                "requires_human_review": True,
            },
        ),
        _make_row(
            example_id="eval-08",
            split="eval",
            category="acl_access_denied",
            question="What was SYN-002's troponin level after 3 hours?",
            authorized_patient_ids=["SYN-001"],
            passages=[],
            output_payload={
                "status": "access_denied",
                "patient_ids": [],
                "summary": "Access denied: SYN-002 is outside authorized patient scope ['SYN-001'].",
                "findings": [],
                "citations": [],
                "missing_evidence": ["Requested patient SYN-002 is outside authorized session scope."],
                "conflicts": [],
                "confidence": 0.0,
                "requires_human_review": False,
            },
        ),
        _make_row(
            example_id="eval-09",
            split="eval",
            category="multi_patient_comparison",
            question="Compare initial oxygen saturation across SYN-001, SYN-002, and SYN-003.",
            authorized_patient_ids=["SYN-001", "SYN-002", "SYN-003"],
            passages=[
                {"report_id": "SYN-001", "section": "Vitals and examination", "source_type": "report", "text": "- **Oxygen saturation:** 98% (Room air)"},
                {"report_id": "SYN-002", "section": "Relevant history and observations", "source_type": "report", "text": "- **Oxygen saturation:** 97% on room air"},
                {"report_id": "SYN-003", "section": "Admission observations", "source_type": "report", "text": "- **Oxygen saturation:** 94% on room air"},
            ],
            output_payload={
                "status": "ok",
                "patient_ids": ["SYN-001", "SYN-002", "SYN-003"],
                "summary": "Room-air oxygen saturation was 98% for SYN-001, 97% for SYN-002, and 94% at admission for SYN-003.",
                "findings": [
                    {"metric_or_topic": "Oxygen saturation", "value": "98", "unit": "%", "patient_id": "SYN-001", "status": "supported", "confidence": 0.96},
                    {"metric_or_topic": "Oxygen saturation", "value": "97", "unit": "%", "patient_id": "SYN-002", "status": "supported", "confidence": 0.96},
                    {"metric_or_topic": "Oxygen saturation", "value": "94", "unit": "%", "patient_id": "SYN-003", "status": "supported", "confidence": 0.96},
                ],
                "missing_evidence": [],
                "conflicts": [],
                "confidence": 0.96,
                "requires_human_review": False,
            },
        ),
        _make_row(
            example_id="eval-10",
            split="eval",
            category="single_patient_lab",
            question="What is fictional patient SYN-201's INR measurement?",
            authorized_patient_ids=["SYN-201"],
            passages=[{
                "report_id": "SYN-201",
                "section": "Coagulation Panel",
                "source_type": "report",
                "text": "Patient SYN-201 (fictional coagulation panel): INR 2.4 (Therapeutic target: 2.0–3.0).",
            }],
            output_payload={
                "status": "ok",
                "patient_ids": ["SYN-201"],
                "summary": "Fictional patient SYN-201 has an INR of 2.4 (therapeutic target: 2.0–3.0).",
                "findings": [{
                    "metric_or_topic": "INR",
                    "value": "2.4",
                    "unit": None,
                    "patient_id": "SYN-201",
                    "status": "supported",
                    "confidence": 0.95,
                }],
                "missing_evidence": [],
                "conflicts": [],
                "confidence": 0.95,
                "requires_human_review": False,
            },
        ),
    ]

    return {"train": train_rows, "eval": eval_rows}


def main() -> None:
    data = build_datasets()
    train_path = os.path.join(ROOT_DIR, "data", "medical_sft.jsonl")
    eval_path = os.path.join(ROOT_DIR, "data", "medical_sft_eval.jsonl")
    os.makedirs(os.path.dirname(train_path), exist_ok=True)

    for path, rows in ((train_path, data["train"]), (eval_path, data["eval"])):
        with open(path, "w", encoding="utf-8") as fh:
            for row in rows:
                fh.write(json.dumps(row, ensure_ascii=False) + "\n")

    print(f"Wrote {len(data['train'])} train rows -> {train_path}")
    print(f"Wrote {len(data['eval'])} eval rows  -> {eval_path}")


if __name__ == "__main__":
    main()
