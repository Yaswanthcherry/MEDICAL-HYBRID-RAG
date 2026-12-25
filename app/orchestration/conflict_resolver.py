"""
Cross-Agent Clinical Conflict Detection & Resolution Engine (Day 14).

Detects disagreements across retrieval branches (Graph vs. Dense/BM25/Hybrid) and
agent outputs for the same `(patient_id, metric)`, applies deterministic evidence
precedence rules (preferring cited structured lab/report records over ungrounded or
stale summaries), downgrades confidence, flags HITL review when unresolved clinical
discrepancies exist, and NEVER fabricates missing diagnoses or tests.
"""
from __future__ import annotations

import re
import uuid
from typing import Any, Dict, List, Optional, Tuple

_PID_RE = re.compile(r"\b(SYN-\d{3})\b", re.IGNORECASE)

_SEP = r"(?:\s+is\b)?\s*[\*:\=\-\s]+"

# Canonical lab/vital numeric extractors. Reference intervals / "<threshold" / ranges are excluded.
_METRIC_PATTERNS: Tuple[Tuple[str, str, re.Pattern[str], float], ...] = (
    (
        "hba1c",
        "%",
        re.compile(rf"(?:HbA1c|glycated\s+hemoglobin)\s*(?:\([^)]*\))?{_SEP}(\d+(?:\.\d+)?)\s*%", re.IGNORECASE),
        0.05,
    ),
    (
        "fasting_glucose",
        "mg/dL",
        re.compile(rf"(?:Fasting\s+plasma\s+glucose|glucose)\s*(?:\([^)]*\))?{_SEP}(\d+(?:\.\d+)?)\s*mg/dL", re.IGNORECASE),
        0.5,
    ),
    (
        "lvef",
        "%",
        re.compile(r"(?:LVEF|left\s+ventricular\s+ejection\s+fraction|ejection\s+fraction)\b[^0-9\n]{0,30}?(\d+(?:\.\d+)?)\s*%", re.IGNORECASE),
        0.5,
    ),
    (
        "troponin_3h",
        "ng/L",
        re.compile(r"(\d+(?:\.\d+)?)\s*ng/L\s+(?:on\s+repeat\s+)?after\s+3\s+hours", re.IGNORECASE),
        0.5,
    ),
    (
        "troponin_0h",
        "ng/L",
        re.compile(rf"High-sensitivity\s+troponin\s+I{_SEP}(\d+(?:\.\d+)?)\s*ng/L\s+at\s+presentation", re.IGNORECASE),
        0.5,
    ),
    (
        "creatinine",
        "mg/dL",
        re.compile(rf"Creatinine{_SEP}(\d+(?:\.\d+)?)\s*mg/dL", re.IGNORECASE),
        0.05,
    ),
    (
        "egfr",
        "mL/min/1.73m2",
        re.compile(rf"eGFR{_SEP}(\d+(?:\.\d+)?)\s*mL/min", re.IGNORECASE),
        1.0,
    ),
    (
        "total_cholesterol",
        "mg/dL",
        re.compile(rf"Total\s+cholesterol{_SEP}(\d+(?:\.\d+)?)\s*mg/dL", re.IGNORECASE),
        1.0,
    ),
    (
        "ldl",
        "mg/dL",
        re.compile(rf"LDL(?:\s+cholesterol)?{_SEP}(\d+(?:\.\d+)?)\s*mg/dL", re.IGNORECASE),
        1.0,
    ),
    (
        "hdl",
        "mg/dL",
        re.compile(rf"HDL(?:\s+cholesterol)?{_SEP}(\d+(?:\.\d+)?)\s*mg/dL", re.IGNORECASE),
        1.0,
    ),
    (
        "triglycerides",
        "mg/dL",
        re.compile(rf"Triglycerides{_SEP}(\d+(?:\.\d+)?)\s*mg/dL", re.IGNORECASE),
        1.0,
    ),
    (
        "crp",
        "mg/L",
        re.compile(rf"\bCRP{_SEP}(\d+(?:\.\d+)?)\s*mg/L", re.IGNORECASE),
        0.5,
    ),
    (
        "spo2",
        "%",
        re.compile(rf"Oxygen\s+saturation{_SEP}(\d+(?:\.\d+)?)\s*%", re.IGNORECASE),
        0.5,
    ),
)

_MED_DOSE_RE = re.compile(
    r"\b(atorvastatin|amoxicillin-clavulanate|paracetamol|aspirin|metformin|insulin)\b[^.\n]{0,45}?(\d+(?:\.\d+)?)\s*mg",
    re.IGNORECASE,
)

# Graph lines look like: `- (SYN-001 [Aarav Mehta])-[:HAS_REPORT]->...-[:CONTAINS_TEST]->(HbA1c: 6.0 % [Ref: ...])`
_GRAPH_LINE_TEST_RE = re.compile(
    r"\(\s*(SYN-\d{3})\b[^)]*\).*?CONTAINS_TEST\]?->\(\s*([^:]+):\s*(\d+(?:\.\d+)?)\s*([^\]\s\)]+)",
    re.IGNORECASE,
)
_GRAPH_LINE_MED_RE = re.compile(
    r"\(\s*(SYN-\d{3})\b[^)]*\).*?TAKES\]?->\(\s*([^:\)]+?)(?::\s*([^)\n]+))?\)",
    re.IGNORECASE,
)


def _canonical_metric_name(raw_name: str) -> str:
    low = (raw_name or "").lower().strip()
    if "hba1c" in low or "glycated" in low:
        return "hba1c"
    if "glucose" in low:
        return "fasting_glucose"
    if "lvef" in low or "ejection fraction" in low:
        return "lvef"
    if "creatinine" in low:
        return "creatinine"
    if "egfr" in low:
        return "egfr"
    if "total cholesterol" in low:
        return "total_cholesterol"
    if "ldl" in low:
        return "ldl"
    if "hdl" in low:
        return "hdl"
    if "triglycerides" in low:
        return "triglycerides"
    if re.search(r"\bcrp\b", low):
        return "crp"
    if "oxygen" in low or "spo2" in low:
        return "spo2"
    return re.sub(r"[^a-z0-9]+", "_", low).strip("_")


def _source_authority_rank(doc: Dict[str, Any]) -> Tuple[int, str]:
    """
    Deterministic authority rank (higher wins conflict resolution):
      3: Grounded structured report chunk (`SYN-XXX` document prose/table with chunk_id)
      2: Hybrid / Dense / BM25 retrieved chunk with citation
      1: Knowledge Graph derived relationship (`retrieval_method == 'graph'`)
      0: Uncited / ungrounded summary text
    """
    src_type = str(doc.get("retrieval_method") or doc.get("source_type") or "").lower()
    section = str(doc.get("section") or "").lower()
    chunk_id = str(doc.get("chunk_id") or "")
    doc_id = str(doc.get("document_id") or "").upper()
    txt = str(doc.get("original_text") or doc.get("text") or "").lower()

    if "graph" in src_type or chunk_id.startswith("graph::"):
        return 1, "knowledge_graph"
    if chunk_id and doc_id.startswith("SYN-") and (
        "laboratory" in section
        or "laboratory results" in txt
        or "investigations" in section
        or "vitals" in section
        or "medication" in section
    ):
        return 3, "structured_clinical_report"
    if chunk_id and doc_id.startswith("SYN-"):
        return 2, "cited_clinical_passage"
    if doc.get("source"):
        return 2, src_type or "cited_passage"
    return 0, "ungrounded_summary"


def _extract_observations(docs: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Extract normalized `(patient_id, metric, value, tolerance, authority, citation)` tuples."""
    observations: List[Dict[str, Any]] = []

    for idx, doc in enumerate(docs or []):
        text = (doc.get("original_text") or doc.get("text") or "").strip()
        if not text:
            continue
        raw_doc_id = str(doc.get("document_id") or "").strip().upper()
        doc_pids = _PID_RE.findall(raw_doc_id)
        default_pid = doc_pids[0].upper() if len(doc_pids) == 1 else ""
        section = str(doc.get("section") or "")
        citation = str(doc.get("chunk_id") or doc.get("source") or f"evidence_{idx+1}")
        auth_rank, src_label = _source_authority_rank(doc)

        # Skip cross-record summary index chunks to prevent multi-patient cross-contamination
        if "cross-record" in section.lower() or "intentional gaps" in section.lower():
            continue

        for line in text.splitlines():
            clean_line = line.strip()
            if not clean_line:
                continue

            # 1. Graph relationship lines carry explicit leading patient_id
            gm = _GRAPH_LINE_TEST_RE.search(clean_line)
            if gm:
                pid = gm.group(1).upper()
                metric = _canonical_metric_name(gm.group(2))
                try:
                    val = float(gm.group(3))
                except ValueError:
                    continue
                unit = gm.group(4)
                # Differentiate troponin 0h vs 3h if tagged
                if "troponin" in metric:
                    metric = "troponin_3h" if "3" in clean_line else "troponin_0h"
                observations.append({
                    "patient_id": pid,
                    "metric": metric,
                    "value": val,
                    "display_value": f"{val:g} {unit}".strip(),
                    "tolerance": 0.05 if unit == "%" else 0.5,
                    "authority": auth_rank,
                    "source_type": src_label,
                    "citation": citation,
                    "snippet": clean_line[:160],
                })
                continue

            gmed = _GRAPH_LINE_MED_RE.search(clean_line)
            if gmed:
                pid = gmed.group(1).upper()
                med_name = gmed.group(2).strip().lower()
                med_dose = (gmed.group(3) or "").strip().lower()
                dose_num = re.search(r"(\d+(?:\.\d+)?)\s*mg", med_dose)
                if dose_num:
                    observations.append({
                        "patient_id": pid,
                        "metric": f"med_dose::{med_name}",
                        "value": float(dose_num.group(1)),
                        "display_value": f"{med_name.title()} {dose_num.group(1)} mg",
                        "tolerance": 0.1,
                        "authority": auth_rank,
                        "source_type": src_label,
                        "citation": citation,
                        "snippet": clean_line[:160],
                    })
                continue

            # Determine scoped patient_id for prose/table line
            line_pids = _PID_RE.findall(clean_line)
            line_pid = line_pids[0].upper() if len(line_pids) == 1 else default_pid
            if not line_pid:
                continue

            # Strip reference ranges `(...)` or `[Ref: ...]` when matching main lab value
            value_part = re.sub(r"\(Reference:[^)]+\)|\(Lab target:[^)]+\)|\[Ref:[^\]]+\]", "", clean_line, flags=re.IGNORECASE)

            for metric, unit, pat, tol in _METRIC_PATTERNS:
                m = pat.search(value_part)
                if m:
                    eff_metric = metric
                    if metric == "spo2" and (
                        "maintaining oxygen saturation" in value_part.lower()
                        or "before discharge" in value_part.lower()
                        or "hospital course" in section.lower()
                    ):
                        eff_metric = "discharge_spo2"
                    raw_val = m.group(1)
                    try:
                        val = float(raw_val)
                    except ValueError:
                        continue
                    disp = f"{raw_val}%" if unit == "%" else f"{raw_val} {unit}".strip()
                    observations.append({
                        "patient_id": line_pid,
                        "metric": eff_metric,
                        "value": val,
                        "raw_value": raw_val,
                        "unit": unit,
                        "display_value": disp,
                        "tolerance": tol,
                        "authority": auth_rank,
                        "source_type": src_label,
                        "citation": citation,
                        "snippet": clean_line[:160],
                    })

            for mm in _MED_DOSE_RE.finditer(clean_line):
                med_name = mm.group(1).lower()
                dose_val = float(mm.group(2))
                observations.append({
                    "patient_id": line_pid,
                    "metric": f"med_dose::{med_name}",
                    "value": dose_val,
                    "display_value": f"{med_name.title()} {dose_val:g} mg",
                    "tolerance": 0.1,
                    "authority": auth_rank,
                    "source_type": src_label,
                    "citation": citation,
                    "snippet": clean_line[:160],
                })

    return observations


class ConflictResolver:
    """Detects and resolves clinical evidence & cross-agent disagreements."""

    def detect_and_resolve(
        self,
        evidence_docs: List[Dict[str, Any]],
        base_confidence: float = 1.0,
        agent_outputs: Optional[List[Dict[str, Any]]] = None,
    ) -> Dict[str, Any]:
        """
        Inspect retrieved documents (and optional agent claims) for disagreements
        on `(patient_id, metric)` pairs.

        Returns structured conflict records, preferred authoritative claims,
        confidence adjustments, and HITL escalation recommendations.
        """
        all_docs = list(evidence_docs or [])
        for ao in agent_outputs or []:
            if isinstance(ao, dict) and ao.get("text"):
                all_docs.append(ao)

        observations = _extract_observations(all_docs)
        grouped: Dict[Tuple[str, str], List[Dict[str, Any]]] = {}
        for obs in observations:
            grouped.setdefault((obs["patient_id"], obs["metric"]), []).append(obs)

        conflicts: List[Dict[str, Any]] = []
        resolutions: List[Dict[str, Any]] = []

        for (pid, metric), group in sorted(grouped.items()):
            # Deduplicate identical source+value observations
            distinct_values: List[Dict[str, Any]] = []
            for item in group:
                if not any(
                    abs(item["value"] - ex["value"]) <= item["tolerance"]
                    and item["citation"] == ex["citation"]
                    for ex in distinct_values
                ):
                    distinct_values.append(item)

            if len(distinct_values) < 2:
                continue

            values_only = [d["value"] for d in distinct_values]
            tol = max(d["tolerance"] for d in distinct_values)
            if (max(values_only) - min(values_only)) <= tol:
                continue

            # Genuine disagreement found for same (patient_id, metric)!
            # Ignore intra-report longitudinal mentions when all sources are pure clinical prose chunks
            src_types = {d["source_type"] for d in distinct_values}
            if src_types.issubset({"structured_clinical_report", "cited_clinical_passage"}) and len(src_types) == 1:
                continue

            ranked = sorted(distinct_values, key=lambda d: d["authority"], reverse=True)
            winner = ranked[0]
            contenders = [c for c in ranked[1:] if abs(c["value"] - winner["value"]) > tol]
            if not contenders:
                continue

            conflict_id = f"CONFLICT-{uuid.uuid4().hex[:8].upper()}"
            claims_summary = [
                {
                    "value": d["display_value"],
                    "source_type": d["source_type"],
                    "citation": d["citation"],
                    "authority_rank": d["authority"],
                    "snippet": d["snippet"],
                }
                for d in [winner] + contenders
            ]
            conflict_rec = {
                "conflict_id": conflict_id,
                "patient_id": pid,
                "metric": metric,
                "claims": claims_summary,
                "preferred_claim": claims_summary[0],
                "resolution_rule": (
                    "prefer_structured_cited_clinical_report"
                    if winner["authority"] > contenders[0]["authority"]
                    else "unresolved_tie_flag_hitl"
                ),
                "confidence_penalty": 0.25,
                "requires_human_review": True,
                "summary": (
                    f"{pid} `{metric}` mismatch: {winner['display_value']} "
                    f"[{winner['source_type']}: {winner['citation']}] vs. "
                    + "; ".join(f"{c['display_value']} [{c['source_type']}: {c['citation']}]" for c in contenders)
                ),
            }
            conflicts.append(conflict_rec)
            resolutions.append({
                "conflict_id": conflict_id,
                "patient_id": pid,
                "metric": metric,
                "selected_value": winner["display_value"],
                "selected_citation": winner["citation"],
            })

        total_penalty = sum(float(c.get("confidence_penalty", 0.25)) for c in conflicts)
        adj_conf = max(0.05, min(1.0, round(float(base_confidence) - total_penalty, 4))) if conflicts else round(max(0.0, min(1.0, float(base_confidence))), 4)
        warning_text = ""
        if conflicts:
            warning_lines = [f"- **{c['conflict_id']}**: {c['summary']}" for c in conflicts]
            warning_text = (
                "⚠️ **Clinical Source Conflict Flagged (Human Review Recommended):**\n"
                + "\n".join(warning_lines)
            )

        return {
            "has_conflicts": bool(conflicts),
            "conflicts_detected": conflicts,
            "resolutions": resolutions,
            "adjusted_confidence": adj_conf,
            "require_human_review_escalation": bool(conflicts),
            "conflict_warning": warning_text,
        }
