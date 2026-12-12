"""
Medical Knowledge Graph Schema Builder (Day 9).

Extracts strictly documented facts from synthetic medical reports into:
- Nodes:
  * Patient (id / patient_id, name, age, sex, assessment_date, facility)
  * Report (id, type / report_type, patient_id, source)
  * Test (id, name, canonical_name, value, numeric_value, unit, reference_range, flag, patient_id)
  * Finding (id, description, section, patient_id)
  * Organism (id, name, specimen, susceptibility, patient_id)
  * Medication (id, name, dosage, status, patient_id)
- Relationships:
  * (Patient)-[:HAS_REPORT]->(Report)
  * (Report)-[:CONTAINS_TEST]->(Test)
  * (Report)-[:HAS_FINDING]->(Finding)
  * (Report)-[:IDENTIFIES]->(Organism)
  * (Patient)-[:TAKES]->(Medication)

Safety invariant: NEVER inserts unverified diagnoses, missing investigations
(e.g., SYN-001 diabetes diagnosis, SYN-002 coronary angiography, SYN-003 smoking history),
or negative/limitation placeholders as positive Finding/Medication/Organism nodes.
Populates Neo4j idempotently via MERGE when reachable and saves a local JSON snapshot
at `scratch/medical_graph_snapshot.json` so GraphRAG runs identically offline.
"""
from __future__ import annotations

import json
import os
import re
from typing import Any, Dict, List, Optional, Tuple

from .neo4j_connection import Neo4jConnection

_ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "../.."))
DEFAULT_CORPUS_PATH = os.path.join(_ROOT_DIR, "data", "synthetic_medical_reports.md")
DEFAULT_SNAPSHOT_PATH = os.path.join(_ROOT_DIR, "scratch", "medical_graph_snapshot.json")

_NEGATIVE_FINDING_MARKERS = (
    "not establish",
    "not documented",
    "does not document",
    "does not state",
    "does not contain",
    "does not include",
    "not listed",
    "not included",
    "not present",
    "no coronary angiography",
    "no final diagnosis",
    "no medication is prescribed",
    "no oral glucose tolerance",
    "no ct chest",
    "no chronic respiratory diagnosis",
    "no growth after",
)

_CANONICAL_TEST_ALIASES = {
    "hba1c": "HbA1c",
    "fasting plasma glucose": "Fasting plasma glucose",
    "total cholesterol": "Total cholesterol",
    "ldl cholesterol": "LDL cholesterol",
    "ldl": "LDL cholesterol",
    "hdl cholesterol": "HDL cholesterol",
    "hdl": "HDL cholesterol",
    "triglycerides": "Triglycerides",
    "creatinine": "Creatinine",
    "egfr": "eGFR",
    "alt": "ALT",
    "hemoglobin": "Hemoglobin",
    "blood pressure": "Blood pressure",
    "pulse": "Pulse",
    "respiratory rate": "Respiratory rate",
    "temperature": "Temperature",
    "bmi": "BMI",
    "oxygen saturation": "Oxygen saturation",
    "12-lead ecg": "12-lead ECG",
    "high-sensitivity troponin i": "High-sensitivity troponin I",
    "echocardiogram": "Echocardiogram (LVEF)",
    "white blood cell count": "White blood cell count",
    "neutrophils": "Neutrophils",
    "platelets": "Platelets",
    "crp": "CRP",
    "sodium": "Sodium",
    "potassium": "Potassium",
}


def _extract_numeric(val_str: str) -> Optional[float]:
    m = re.search(r"[-+]?\d+(?:\.\d+)?", val_str or "")
    if not m:
        return None
    try:
        return float(m.group(0))
    except ValueError:
        return None


def _parse_bullet_kv(line: str) -> Optional[Tuple[str, str]]:
    m = re.match(r"^\s*-\s*\*\*(.+?):\*\*\s*(.+)$", line.strip())
    if not m:
        return None
    return m.group(1).strip(), m.group(2).strip()


def _parse_test_value(name: str, raw_val: str) -> Dict[str, Any]:
    """Parse structured test value, numeric value, unit, reference range, and flag."""
    flag = ""
    flag_m = re.search(r"\[Flag:\s*([^\]]+)\]", raw_val, flags=re.IGNORECASE)
    if flag_m:
        flag = flag_m.group(1).strip()

    ref_range = ""
    ref_m = re.search(r"\((?:Reference|Lab target):\s*([^)]+)\)", raw_val, flags=re.IGNORECASE)
    if ref_m:
        ref_range = ref_m.group(1).strip()

    cleaned_val = re.sub(r"\[Flag:[^\]]+\]", "", raw_val, flags=re.IGNORECASE)
    cleaned_val = re.sub(r"\((?:Reference|Lab target):[^)]+\)", "", cleaned_val, flags=re.IGNORECASE).strip()

    # Special handling for echocardiogram LVEF & troponin values
    canonical = _CANONICAL_TEST_ALIASES.get(name.lower(), name)
    unit = ""
    if name.lower() == "echocardiogram":
        lvef_m = re.search(r"LVEF\)\s*estimated\s*at\s*(\d+(?:\.\d+)?)\s*%", raw_val, flags=re.IGNORECASE)
        numeric_val = float(lvef_m.group(1)) if lvef_m else _extract_numeric(cleaned_val)
        unit = "%"
        value_display = f"{lvef_m.group(1)}% ({cleaned_val})" if lvef_m else cleaned_val
    elif name.lower() == "high-sensitivity troponin i":
        numeric_val = _extract_numeric(cleaned_val)
        unit = "ng/L"
        value_display = cleaned_val
        thr_m = re.search(r"lists\s*(<\d+\s*ng/L)", raw_val, flags=re.IGNORECASE)
        if thr_m:
            ref_range = thr_m.group(1)
    else:
        numeric_val = _extract_numeric(cleaned_val)
        value_display = cleaned_val
        u_m = re.match(r"^\s*[-+]?\d+(?:\.\d+)?(?:/\d+(?:\.\d+)?)?\s*([%°a-zA-Z/²³×¹⁰]+)", cleaned_val)
        if u_m:
            unit = u_m.group(1).strip()

    return {
        "name": canonical,
        "raw_name": name,
        "value": value_display,
        "numeric_value": numeric_val,
        "unit": unit,
        "reference_range": ref_range,
        "flag": flag,
    }


def extract_graph_from_markdown(markdown_path: str = DEFAULT_CORPUS_PATH) -> Dict[str, Any]:
    """Parse documented Patient, Report, Test, Finding, Organism, and Medication entities."""
    with open(markdown_path, "r", encoding="utf-8") as f:
        text = f.read()

    source_name = os.path.basename(markdown_path)

    # Split into PATIENT RECORD blocks
    blocks = re.split(r"(?=^##\s+PATIENT RECORD\s+\d+)", text, flags=re.MULTILINE)
    patients: List[Dict[str, Any]] = []
    reports: List[Dict[str, Any]] = []
    tests: List[Dict[str, Any]] = []
    findings: List[Dict[str, Any]] = []
    organisms: List[Dict[str, Any]] = []
    medications: List[Dict[str, Any]] = []
    relationships: List[Dict[str, Any]] = []

    for block in blocks:
        header_m = re.match(r"^##\s+PATIENT RECORD\s+\d+\s+[—-]\s+(.+)$", block.strip(), flags=re.MULTILINE)
        if not header_m:
            continue
        report_type = header_m.group(1).strip().title()

        # Metadata bullets at top of block
        doc_id_m = re.search(r"\*\*Document ID:\*\*\s*(SYN-\d{3})", block)
        if not doc_id_m:
            continue
        patient_id = doc_id_m.group(1).upper()
        report_id = f"{patient_id}-REPORT"

        name_m = re.search(r"\*\*Patient:\*\*\s*([^\n(]+)", block)
        age_m = re.search(r"\*\*Age:\*\*\s*(\d+)\s*years", block)
        sex_m = re.search(r"\*\*Sex:\*\*\s*([^\n]+)", block)
        date_m = re.search(r"\*\*(?:Assessment date|Admission):\*\*\s*([^\n]+)", block)
        fac_m = re.search(r"\*\*Facility:\*\*\s*([^\n]+)", block)

        patient_node = {
            "id": patient_id,
            "patient_id": patient_id,
            "name": name_m.group(1).strip() if name_m else patient_id,
            "age": int(age_m.group(1)) if age_m else None,
            "sex": sex_m.group(1).strip() if sex_m else "",
            "assessment_date": date_m.group(1).strip() if date_m else "",
            "facility": fac_m.group(1).strip() if fac_m else "",
            "source": source_name,
        }
        patients.append(patient_node)

        report_node = {
            "id": report_id,
            "report_id": report_id,
            "type": report_type,
            "report_type": report_type,
            "patient_id": patient_id,
            "source": source_name,
        }
        reports.append(report_node)
        relationships.append({
            "source_label": "Patient",
            "source_id": patient_id,
            "type": "HAS_REPORT",
            "target_label": "Report",
            "target_id": report_id,
        })

        # Walk sub-sections inside the patient block
        sub_sections = re.split(r"(?=^###\s+)", block, flags=re.MULTILINE)
        for sec in sub_sections:
            sec_h = re.match(r"^###\s+(.+)$", sec.strip(), flags=re.MULTILINE)
            if not sec_h:
                continue
            sec_title = sec_h.group(1).strip()
            sec_low = sec_title.lower()

            # Strictly skip Record limitations sections to avoid ingesting negative traps
            if "record limitations" in sec_low or "intentional gaps" in sec_low:
                continue

            lines = sec.splitlines()[1:]

            # 1. Vitals, Laboratory results, Investigations, Observations
            if any(k in sec_low for k in ("vitals", "laboratory", "investigations", "observations")):
                for ln in lines:
                    kv = _parse_bullet_kv(ln)
                    if not kv:
                        continue
                    k, v = kv
                    k_low = k.lower()
                    v_low = v.lower()
                    if "smoking" in k_low or "not documented" in v_low or "known conditions" in k_low:
                        if "known conditions" in k_low and "not documented" not in v_low:
                            fid = f"{patient_id}::FIND::{len(findings)+1}"
                            findings.append({
                                "id": fid,
                                "description": f"{k}: {v}",
                                "section": sec_title,
                                "patient_id": patient_id,
                                "source": source_name,
                            })
                            relationships.append({
                                "source_label": "Report",
                                "source_id": report_id,
                                "type": "HAS_FINDING",
                                "target_label": "Finding",
                                "target_id": fid,
                            })
                        continue

                    if k_low == "lipid profile":
                        # Expand embedded lipid profile into individual Test nodes for direct ranking/comparison
                        for part in v.split(";"):
                            clean_part = part.strip(" .")
                            pm = re.match(r"^\s*([A-Za-z\s]+?)\s+(\d+(?:\.\d+)?\s*mg/dL)\s*$", clean_part)
                            if pm:
                                t_name, t_raw = pm.group(1).strip(), pm.group(2).strip()
                                parsed_t = _parse_test_value(t_name, t_raw)
                                tid = f"{patient_id}::TEST::{parsed_t['name'].lower().replace(' ', '_')}"
                                t_node = {"id": tid, "patient_id": patient_id, "category": sec_title, "source": source_name, **parsed_t}
                                tests.append(t_node)
                                relationships.append({
                                    "source_label": "Report",
                                    "source_id": report_id,
                                    "type": "CONTAINS_TEST",
                                    "target_label": "Test",
                                    "target_id": tid,
                                })
                        continue

                    parsed_t = _parse_test_value(k, v)
                    tid = f"{patient_id}::TEST::{parsed_t['name'].lower().replace(' ', '_')}"
                    t_node = {"id": tid, "patient_id": patient_id, "category": sec_title, "source": source_name, **parsed_t}
                    tests.append(t_node)
                    relationships.append({
                        "source_label": "Report",
                        "source_id": report_id,
                        "type": "CONTAINS_TEST",
                        "target_label": "Test",
                        "target_id": tid,
                    })

                    # Also store ECG / Echocardiogram / Chest X-ray qualitative summaries as Finding nodes
                    if k_low in ("12-lead ecg", "echocardiogram", "chest x-ray"):
                        fid = f"{patient_id}::FIND::{len(findings)+1}"
                        findings.append({
                            "id": fid,
                            "description": f"{k}: {v}",
                            "section": sec_title,
                            "patient_id": patient_id,
                            "source": source_name,
                        })
                        relationships.append({
                            "source_label": "Report",
                            "source_id": report_id,
                            "type": "HAS_FINDING",
                            "target_label": "Finding",
                            "target_id": fid,
                        })

            # 2. Imaging and microbiology -> Finding + Organism
            elif "imaging and microbiology" in sec_low:
                for ln in lines:
                    kv = _parse_bullet_kv(ln)
                    if not kv:
                        continue
                    k, v = kv
                    k_low = k.lower()
                    if "sputum culture" in k_low:
                        org_m = re.match(r"^([A-Z][a-z]+\s+[a-z]+)\s+isolated", v)
                        org_name = org_m.group(1).strip() if org_m else v.split(";")[0].strip()
                        susc_m = re.search(r"susceptible to\s+([^\.;]+)", v, flags=re.IGNORECASE)
                        oid = f"{patient_id}::ORG::{org_name.lower().replace(' ', '_')}"
                        organisms.append({
                            "id": oid,
                            "name": org_name,
                            "specimen": "Sputum culture",
                            "susceptibility": susc_m.group(1).strip() if susc_m else "",
                            "patient_id": patient_id,
                            "source": source_name,
                        })
                        relationships.append({
                            "source_label": "Report",
                            "source_id": report_id,
                            "type": "IDENTIFIES",
                            "target_label": "Organism",
                            "target_id": oid,
                        })
                    elif "no growth" not in v.lower():
                        fid = f"{patient_id}::FIND::{len(findings)+1}"
                        findings.append({
                            "id": fid,
                            "description": f"{k}: {v}",
                            "section": sec_title,
                            "patient_id": patient_id,
                            "source": source_name,
                        })
                        relationships.append({
                            "source_label": "Report",
                            "source_id": report_id,
                            "type": "HAS_FINDING",
                            "target_label": "Finding",
                            "target_id": fid,
                        })

            # 3. Medications (Medication reconciliation OR Discharge diagnosis and medications)
            elif "medication" in sec_low or "discharge diagnosis" in sec_low:
                in_med_list = False
                for ln in lines:
                    stripped = ln.strip()
                    if "**discharge medications:**" in stripped.lower():
                        in_med_list = True
                        continue
                    kv = _parse_bullet_kv(stripped)
                    if kv:
                        k, v = kv
                        k_low, v_low = k.lower(), v.lower()
                        if "discharge diagnosis recorded" in k_low:
                            fid = f"{patient_id}::FIND::{len(findings)+1}"
                            findings.append({
                                "id": fid,
                                "description": f"{k}: {v}",
                                "section": sec_title,
                                "patient_id": patient_id,
                                "source": source_name,
                            })
                            relationships.append({
                                "source_label": "Report",
                                "source_id": report_id,
                                "type": "HAS_FINDING",
                                "target_label": "Finding",
                                "target_id": fid,
                            })
                            in_med_list = False
                            continue
                        if "not listed" in v_low or "not documented" in v_low:
                            continue
                        mid = f"{patient_id}::MED::{k.lower().replace(' ', '_')}"
                        medications.append({
                            "id": mid,
                            "name": k,
                            "dosage": v,
                            "status": "documented",
                            "patient_id": patient_id,
                            "source": source_name,
                        })
                        relationships.append({
                            "source_label": "Patient",
                            "source_id": patient_id,
                            "type": "TAKES",
                            "target_label": "Medication",
                            "target_id": mid,
                        })
                    elif in_med_list and stripped.startswith("- "):
                        med_txt = stripped[2:].strip()
                        med_m = re.match(r"^([A-Za-z0-9\-]+)\s+(.+)$", med_txt)
                        if med_m:
                            m_name, m_dose = med_m.group(1).strip(), med_m.group(2).strip()
                            mid = f"{patient_id}::MED::{m_name.lower().replace(' ', '_')}"
                            medications.append({
                                "id": mid,
                                "name": m_name,
                                "dosage": m_dose,
                                "status": "discharge_medication",
                                "patient_id": patient_id,
                                "source": source_name,
                            })
                            relationships.append({
                                "source_label": "Patient",
                                "source_id": patient_id,
                                "type": "TAKES",
                                "target_label": "Medication",
                                "target_id": mid,
                            })

            # 4. Assessment / Cardiology impression / Hospital course -> Verified positive sentences only
            elif any(k in sec_low for k in ("assessment", "impression", "hospital course")):
                prose = " ".join(ln.strip() for ln in lines if ln.strip() and not ln.strip().startswith("#"))
                for sent in re.split(r"(?<=[.!?])\s+", prose):
                    s = sent.strip()
                    s_low = s.lower()
                    if len(s) < 12:
                        continue
                    if any(neg in s_low for neg in _NEGATIVE_FINDING_MARKERS):
                        continue
                    fid = f"{patient_id}::FIND::{len(findings)+1}"
                    findings.append({
                        "id": fid,
                        "description": s,
                        "section": sec_title,
                        "patient_id": patient_id,
                        "source": source_name,
                    })
                    relationships.append({
                        "source_label": "Report",
                        "source_id": report_id,
                        "type": "HAS_FINDING",
                        "target_label": "Finding",
                        "target_id": fid,
                    })

        # Ensure oxygen saturation after clinical improvement in SYN-003 hospital course doesn't overwrite admission 94%,
        # keep Tests deduplicated by id
    seen_test_ids = set()
    unique_tests: List[Dict[str, Any]] = []
    for t in tests:
        if t["id"] not in seen_test_ids:
            seen_test_ids.add(t["id"])
            unique_tests.append(t)

    # Deduplicate relationships cleanly
    seen_rels = set()
    unique_rels: List[Dict[str, Any]] = []
    for rel in relationships:
        key = (rel["source_label"], rel["source_id"], rel["type"], rel["target_label"], rel["target_id"])
        if key not in seen_rels:
            seen_rels.add(key)
            unique_rels.append(rel)

    return {
        "source": source_name,
        "nodes": {
            "Patient": patients,
            "Report": reports,
            "Test": unique_tests,
            "Finding": findings,
            "Organism": organisms,
            "Medication": medications,
        },
        "relationships": unique_rels,
        "stats": {
            "Patient": len(patients),
            "Report": len(reports),
            "Test": len(unique_tests),
            "Finding": len(findings),
            "Organism": len(organisms),
            "Medication": len(medications),
            "relationships": len(unique_rels),
        },
    }


def save_graph_snapshot(graph_data: Dict[str, Any], snapshot_path: str = DEFAULT_SNAPSHOT_PATH) -> str:
    os.makedirs(os.path.dirname(snapshot_path), exist_ok=True)
    with open(snapshot_path, "w", encoding="utf-8") as f:
        json.dump(graph_data, f, indent=2)
    return snapshot_path


def load_graph_snapshot(snapshot_path: str = DEFAULT_SNAPSHOT_PATH) -> Optional[Dict[str, Any]]:
    if not os.path.exists(snapshot_path):
        return None
    with open(snapshot_path, "r", encoding="utf-8") as f:
        return json.load(f)


def populate_neo4j(graph_data: Dict[str, Any], conn: Neo4jConnection) -> Dict[str, Any]:
    """Push nodes and relationships idempotently via MERGE Cypher queries."""
    status = conn.test_connection()
    if not status.get("available"):
        return {
            "neo4j_populated": False,
            "mode": "snapshot_fallback",
            "reason": status.get("error"),
        }

    nodes = graph_data["nodes"]

    for p in nodes["Patient"]:
        conn.run_cypher(
            """
            MERGE (p:Patient {id: $id})
            SET p.patient_id = $patient_id,
                p.name = $name,
                p.age = $age,
                p.sex = $sex,
                p.assessment_date = $assessment_date,
                p.facility = $facility,
                p.source = $source
            """,
            p,
            raise_on_error=True,
        )

    for r in nodes["Report"]:
        conn.run_cypher(
            """
            MERGE (r:Report {id: $id})
            SET r.report_id = $report_id,
                r.type = $type,
                r.report_type = $report_type,
                r.patient_id = $patient_id,
                r.source = $source
            WITH r
            MATCH (p:Patient {id: $patient_id})
            MERGE (p)-[:HAS_REPORT]->(r)
            """,
            r,
            raise_on_error=True,
        )

    for t in nodes["Test"]:
        conn.run_cypher(
            """
            MERGE (t:Test {id: $id})
            SET t.name = $name,
                t.raw_name = $raw_name,
                t.value = $value,
                t.numeric_value = $numeric_value,
                t.unit = $unit,
                t.reference_range = $reference_range,
                t.flag = $flag,
                t.patient_id = $patient_id,
                t.category = $category,
                t.source = $source
            WITH t
            MATCH (r:Report {patient_id: $patient_id})
            MERGE (r)-[:CONTAINS_TEST]->(t)
            """,
            t,
            raise_on_error=True,
        )

    for fd in nodes["Finding"]:
        conn.run_cypher(
            """
            MERGE (f:Finding {id: $id})
            SET f.description = $description,
                f.section = $section,
                f.patient_id = $patient_id,
                f.source = $source
            WITH f
            MATCH (r:Report {patient_id: $patient_id})
            MERGE (r)-[:HAS_FINDING]->(f)
            """,
            fd,
            raise_on_error=True,
        )

    for org in nodes["Organism"]:
        conn.run_cypher(
            """
            MERGE (o:Organism {id: $id})
            SET o.name = $name,
                o.specimen = $specimen,
                o.susceptibility = $susceptibility,
                o.patient_id = $patient_id,
                o.source = $source
            WITH o
            MATCH (r:Report {patient_id: $patient_id})
            MERGE (r)-[:IDENTIFIES]->(o)
            """,
            org,
            raise_on_error=True,
        )

    for med in nodes["Medication"]:
        conn.run_cypher(
            """
            MERGE (m:Medication {id: $id})
            SET m.name = $name,
                m.dosage = $dosage,
                m.status = $status,
                m.patient_id = $patient_id,
                m.source = $source
            WITH m
            MATCH (p:Patient {id: $patient_id})
            MERGE (p)-[:TAKES]->(m)
            """,
            med,
            raise_on_error=True,
        )

    return {
        "neo4j_populated": True,
        "mode": "neo4j",
        "stats": graph_data["stats"],
    }


def build_medical_graph(
    corpus_path: str = DEFAULT_CORPUS_PATH,
    snapshot_path: str = DEFAULT_SNAPSHOT_PATH,
    conn: Optional[Neo4jConnection] = None,
) -> Dict[str, Any]:
    """Build knowledge graph from *corpus_path*, save JSON snapshot, and sync Neo4j if available."""
    graph_data = extract_graph_from_markdown(corpus_path)
    saved_to = save_graph_snapshot(graph_data, snapshot_path)

    own_conn = conn is None
    active_conn = conn or Neo4jConnection()
    sync_status = populate_neo4j(graph_data, active_conn)
    if own_conn:
        active_conn.close()

    return {
        "snapshot_path": saved_to,
        "stats": graph_data["stats"],
        "sync": sync_status,
        "graph_data": graph_data,
    }


if __name__ == "__main__":
    report = build_medical_graph()
    print(json.dumps({k: v for k, v in report.items() if k != "graph_data"}, indent=2))
