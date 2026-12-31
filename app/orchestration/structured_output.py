"""
Reliable JSON Parser, Bounded Repair Retries & Deterministic Clinical Fallback (Day 16).

Parses raw LLM outputs (clean JSON, Markdown code fences, or mixed prose) into strict
`StructuredMedicalResponse` contracts, enforces patient ACL isolation across
`patient_ids`, `findings`, and `citations`, executes up to `max_retries=2` targeted
repair calls with exact Pydantic validation error feedback, and builds a safe
deterministic fallback directly from grounded retrieved documents when repairs fail
or the LLM is unavailable.
"""
from __future__ import annotations

import hashlib
import json
import re
from typing import Any, Callable, Dict, List, Optional, Tuple

from pydantic import ValidationError

from orchestration.conflict_resolver import _extract_observations
from schemas.clinical_output import (
    ABSTENTION_MESSAGE,
    ACCESS_DENIED_MESSAGE,
    DEFAULT_CLINICAL_DISCLAIMER,
    CitationRecord,
    ClinicalFinding,
    StructuredMedicalResponse,
)

_PID_RE = re.compile(r"\bSYN-\d{3}\b", re.IGNORECASE)
_CODE_FENCE_RE = re.compile(r"```(?:json)?\s*([\s\S]*?)```", re.IGNORECASE)


def _normalize_source_type(doc: Dict[str, Any]) -> str:
    raw = str(doc.get("retrieval_method") or doc.get("source_type") or doc.get("source") or "").lower()
    if "graph" in raw:
        return "graph"
    if "bm25" in raw:
        return "bm25"
    if "vector" in raw or "dense" in raw:
        return "dense"
    if "report" in raw or "contextual" in raw or "fixed" in raw or "semantic" in raw or "parent" in raw:
        return "report"
    return "hybrid"


def build_citations_from_docs(
    retrieved_documents: Optional[List[Dict[str, Any]]],
    authorized_patient_ids: Optional[List[str]] = None,
    limit: int = 8,
) -> List[Dict[str, Any]]:
    """Build normalized `CitationRecord` dicts from retrieved documents, honoring ACL scope."""
    auth_set = {
        p.strip().upper()
        for p in (authorized_patient_ids or [])
        if isinstance(p, str) and p.strip()
    }
    citations: List[Dict[str, Any]] = []
    seen = set()
    for doc in retrieved_documents or []:
        if not isinstance(doc, dict):
            continue
        raw_doc_id = str(doc.get("document_id") or doc.get("patient_id") or "CORPUS").strip().upper()
        doc_pids = {m.upper() for m in _PID_RE.findall(raw_doc_id)}
        if auth_set and doc_pids and not doc_pids.issubset(auth_set):
            continue
        section = str(doc.get("section") or "Clinical Record").strip() or "Clinical Record"
        raw_text = (doc.get("original_text") or doc.get("text") or section or raw_doc_id).strip()
        excerpt_hash = hashlib.sha256(raw_text.encode("utf-8")).hexdigest()[:16]
        key = (raw_doc_id, section, excerpt_hash)
        if key in seen:
            continue
        seen.add(key)
        rec = CitationRecord(
            report_id=raw_doc_id or "CORPUS",
            section=section,
            source_type=_normalize_source_type(doc),  # type: ignore[arg-type]
            excerpt_hash=excerpt_hash,
        )
        citations.append(rec.model_dump())
        if len(citations) >= limit:
            break
    return citations


def extract_json_candidates(raw_text: str) -> List[str]:
    """Extract candidate JSON object substrings from raw text, code fences, or mixed prose."""
    text = (raw_text or "").strip()
    if not text:
        return []

    candidates: List[str] = []
    if text.startswith("{") and text.endswith("}"):
        candidates.append(text)

    for m in _CODE_FENCE_RE.finditer(text):
        inner = m.group(1).strip()
        if inner and inner not in candidates:
            candidates.append(inner)

    # Balanced top-level `{...}` scanner for mixed prose
    depth = 0
    in_str = False
    escape = False
    start_idx: Optional[int] = None
    for idx, ch in enumerate(text):
        if in_str:
            if escape:
                escape = False
            elif ch == "\\":
                escape = True
            elif ch == '"':
                in_str = False
            continue
        if ch == '"':
            in_str = True
        elif ch == "{":
            if depth == 0:
                start_idx = idx
            depth += 1
        elif ch == "}":
            if depth > 0:
                depth -= 1
                if depth == 0 and start_idx is not None:
                    snippet = text[start_idx : idx + 1].strip()
                    if snippet not in candidates:
                        candidates.append(snippet)
                    start_idx = None

    return candidates


def validate_clinical_output_acl(
    data: Dict[str, Any],
    authorized_patient_ids: Optional[List[str]] = None,
) -> List[Dict[str, Any]]:
    """Verify no unauthorized `SYN-XXX` patient IDs appear in `patient_ids`, `findings`, or `citations`."""
    auth_set = {
        p.strip().upper()
        for p in (authorized_patient_ids or [])
        if isinstance(p, str) and p.strip()
    }
    if not auth_set:
        return []

    referenced: List[str] = []

    def _collect(val: Any) -> None:
        if isinstance(val, str):
            for m in _PID_RE.findall(val):
                up = m.upper()
                if up not in referenced:
                    referenced.append(up)

    for p in data.get("patient_ids") or []:
        _collect(p)
    for f in data.get("findings") or []:
        if isinstance(f, dict):
            _collect(f.get("patient_id"))
    for c in data.get("citations") or []:
        if isinstance(c, dict):
            _collect(c.get("report_id"))

    unauthorized = [pid for pid in referenced if pid not in auth_set]
    if unauthorized:
        return [{
            "error_type": "unauthorized_patient_leak",
            "unauthorized_patient_ids": unauthorized,
            "authorized_patient_ids": sorted(auth_set),
            "message": f"Output references unauthorized patient ID(s) {unauthorized} outside scope {sorted(auth_set)}.",
        }]
    return []


def build_abstention_structured_output(
    *,
    reason: str,
    missing_evidence: Optional[List[str]] = None,
    patient_ids: Optional[List[str]] = None,
    retrieved_documents: Optional[List[Dict[str, Any]]] = None,
    authorized_patient_ids: Optional[List[str]] = None,
    access_denied: bool = False,
) -> Dict[str, Any]:
    """Build deterministic short-circuit abstention or access-denied StructuredMedicalResponse."""
    auth_set = {
        p.strip().upper()
        for p in (authorized_patient_ids or [])
        if isinstance(p, str) and p.strip()
    }
    scoped_pids = [
        p.strip().upper()
        for p in (patient_ids or [])
        if isinstance(p, str) and p.strip() and (not auth_set or p.strip().upper() in auth_set)
    ]
    if access_denied:
        model = StructuredMedicalResponse(
            status="access_denied",
            patient_ids=scoped_pids,
            summary=ACCESS_DENIED_MESSAGE,
            findings=[],
            citations=[],
            missing_evidence=list(missing_evidence or [reason or "Unauthorized patient scope."]),
            conflicts=[],
            confidence=0.0,
            requires_human_review=False,
            disclaimer=DEFAULT_CLINICAL_DISCLAIMER,
            parse_mode="short_circuit_abstention",
            repair_attempts=0,
        )
        return model.model_dump()

    cits = build_citations_from_docs(retrieved_documents, authorized_patient_ids=authorized_patient_ids, limit=4)
    gaps = list(missing_evidence or ([reason] if reason else ["Required clinical evidence is not documented."]))
    model = StructuredMedicalResponse(
        status="abstained",
        patient_ids=scoped_pids,
        summary=ABSTENTION_MESSAGE,
        findings=[],
        citations=cits,
        missing_evidence=gaps,
        conflicts=[],
        confidence=0.0,
        requires_human_review=False,
        disclaimer=DEFAULT_CLINICAL_DISCLAIMER,
        parse_mode="short_circuit_abstention",
        repair_attempts=0,
    )
    return model.model_dump()


def build_deterministic_fallback(
    *,
    expected_patient_ids: Optional[List[str]] = None,
    authorized_patient_ids: Optional[List[str]] = None,
    retrieved_documents: Optional[List[Dict[str, Any]]] = None,
    conflicts: Optional[List[Dict[str, Any]]] = None,
    base_confidence: float = 0.70,
    requires_human_review: bool = False,
    repair_attempts: int = 0,
    summary_hint: str = "",
) -> Dict[str, Any]:
    """
    Construct a strictly grounded `StructuredMedicalResponse` deterministically from
    validated retrieved chunks and detected conflicts without inventing values.
    """
    docs = list(retrieved_documents or [])
    auth_set = {
        p.strip().upper()
        for p in (authorized_patient_ids or [])
        if isinstance(p, str) and p.strip()
    }
    if auth_set:
        docs = [
            d for d in docs
            if not _PID_RE.findall(str(d.get("document_id") or ""))
            or set(m.upper() for m in _PID_RE.findall(str(d.get("document_id") or ""))).issubset(auth_set)
        ]

    cits = build_citations_from_docs(docs, authorized_patient_ids=authorized_patient_ids, limit=6)
    conflict_list = list(conflicts or [])
    conflicted_keys = {(str(c.get("patient_id") or "").upper(), str(c.get("metric") or "")) for c in conflict_list}

    obs = _extract_observations(docs)
    seen_finding_keys = set()
    per_patient_findings: Dict[str, List[ClinicalFinding]] = {}
    # Prefer highest authority observation per (patient_id, metric)
    for item in sorted(obs, key=lambda o: o.get("authority", 0), reverse=True):
        pid = item["patient_id"]
        if auth_set and pid not in auth_set:
            continue
        metric = item["metric"]
        if (pid, metric) in seen_finding_keys:
            continue
        seen_finding_keys.add((pid, metric))
        is_conflicted = (pid, metric) in conflicted_keys
        if item.get("raw_value") is not None:
            val_str = str(item["raw_value"])
            unit_str = str(item.get("unit") or "").strip() or None
        else:
            parts = str(item.get("display_value") or "").split(" ", 1)
            val_str = parts[0] if parts else str(item.get("value", ""))
            unit_str = parts[1] if len(parts) > 1 and parts[1].strip() else None
        per_patient_findings.setdefault(pid, []).append(
            ClinicalFinding(
                metric_or_topic=metric,
                value=val_str,
                unit=unit_str,
                patient_id=pid,
                status="conflicted" if is_conflicted else "supported",
                confidence=0.35 if is_conflicted else min(0.85, max(0.25, float(base_confidence))),
            )
        )

    # Supplement microbiology organism facts cleanly when present in retrieved chunks
    for d in docs:
        d_txt = (d.get("original_text") or d.get("text") or "").strip()
        d_pid = str(d.get("document_id") or "").strip().upper()
        if auth_set and d_pid and d_pid not in auth_set:
            continue
        org_m = re.search(r"Sputum\s+culture[*:\s]+([A-Z][a-z]+\s+[a-z]+)", d_txt, re.IGNORECASE)
        if org_m and (d_pid or "CORPUS", "sputum_culture") not in seen_finding_keys:
            pid_k = d_pid if _PID_RE.match(d_pid) else None
            seen_finding_keys.add((pid_k or "CORPUS", "sputum_culture"))
            per_patient_findings.setdefault(pid_k or "CORPUS", []).insert(
                0,
                ClinicalFinding(
                    metric_or_topic="sputum_culture",
                    value=org_m.group(1).strip(),
                    unit=None,
                    patient_id=pid_k,
                    status="supported",
                    confidence=min(0.85, max(0.25, float(base_confidence))),
                ),
            )

    # Round-robin findings across patients so multi-patient comparisons cover every patient cleanly
    findings: List[ClinicalFinding] = []
    ordered_pids = list(dict.fromkeys([p.upper() for p in (expected_patient_ids or [])] + list(per_patient_findings.keys())))
    queues = {pid: list(per_patient_findings.get(pid, [])) for pid in ordered_pids if per_patient_findings.get(pid)}
    while queues and len(findings) < 12:
        for pid in list(queues.keys()):
            if queues[pid]:
                findings.append(queues[pid].pop(0))
            if not queues[pid]:
                del queues[pid]
            if len(findings) >= 12:
                break

    pids: List[str] = []
    for p in list(expected_patient_ids or []) + [c.get("report_id", "") for c in cits]:
        for m in _PID_RE.findall(str(p)):
            up = m.upper()
            if (not auth_set or up in auth_set) and up not in pids:
                pids.append(up)

    if not docs:
        return build_abstention_structured_output(
            reason="No authorized documents available for deterministic fallback.",
            patient_ids=pids,
            authorized_patient_ids=authorized_patient_ids,
        )

    if findings:
        facts_str = "; ".join(
            f"{f.patient_id or 'Record'} {f.metric_or_topic}={f.value}{('%' if f.unit == '%' else (' ' + f.unit)) if f.unit else ''}"
            for f in findings[:10]
        )
        summary = f"Grounded fallback summary from cited clinical reports ({len(cits)} source(s)): {facts_str}."
    elif summary_hint and "{" not in summary_hint:
        summary = summary_hint.strip()[:600]
    else:
        excerpts = " | ".join(
            f"[{str(d.get('document_id') or 'CORPUS')} - {str(d.get('section') or 'Clinical Record')}]: "
            f"{(d.get('original_text') or d.get('text') or '').strip()[:220]}"
            for d in docs[:3]
            if (d.get("original_text") or d.get("text"))
        )
        summary = f"Grounded fallback summary from cited clinical reports: {excerpts}" if excerpts else "Grounded evidence retrieved."

    if conflict_list:
        summary += " Note: Conflicting values detected across sources; human review is required."

    status_val = "conflict_flagged" if conflict_list else "ok"
    eff_conf = max(0.05, min(0.75, float(base_confidence)))
    if conflict_list:
        eff_conf = min(eff_conf, 0.45)

    model = StructuredMedicalResponse(
        status=status_val,  # type: ignore[arg-type]
        patient_ids=pids,
        summary=summary,
        findings=findings,
        citations=cits,
        missing_evidence=[],
        conflicts=conflict_list,
        confidence=round(eff_conf, 4),
        requires_human_review=bool(requires_human_review or conflict_list),
        disclaimer=DEFAULT_CLINICAL_DISCLAIMER,
        parse_mode="deterministic_fallback",
        repair_attempts=min(2, max(0, int(repair_attempts))),
    )
    return model.model_dump()


def render_structured_summary(structured: Dict[str, Any]) -> str:
    """Render concise human-readable text from a validated `StructuredMedicalResponse` dict."""
    status = structured.get("status", "ok")
    if status == "access_denied":
        return ACCESS_DENIED_MESSAGE
    if status == "abstained":
        return ABSTENTION_MESSAGE

    summary = str(structured.get("summary") or "").strip()
    findings = structured.get("findings") or []
    citations = structured.get("citations") or []

    lines: List[str] = [summary] if summary else []
    if findings:
        f_bullets = []
        for f in findings[:8]:
            pid = f.get("patient_id") or "Record"
            u = f.get("unit")
            unit = ("%" if u == "%" else f" {u}") if u else ""
            flag = " *(conflicted)*" if f.get("status") == "conflicted" else ""
            f_bullets.append(f"- **{pid} · {f.get('metric_or_topic')}**: {f.get('value')}{unit}{flag}")
        lines.append("\n".join(f_bullets))
    if citations:
        c_refs = ", ".join(f"[{c.get('report_id')}: {c.get('section')}]" for c in citations[:5])
        lines.append(f"**Citations:** {c_refs}")
    return "\n\n".join(lines).strip() or ABSTENTION_MESSAGE


def _coerce_llm_payload(
    raw_dict: Dict[str, Any],
    *,
    expected_patient_ids: Optional[List[str]],
    authorized_patient_ids: Optional[List[str]],
    retrieved_documents: Optional[List[Dict[str, Any]]],
    conflicts: Optional[List[Dict[str, Any]]],
    parse_mode: str,
    repair_attempts: int,
    requires_human_review: bool,
    base_confidence: float,
) -> Tuple[Optional[StructuredMedicalResponse], List[Dict[str, Any]]]:
    """Validate a candidate parsed JSON dict without mutating forbidden fields or hiding errors."""
    if not isinstance(raw_dict, dict):
        return None, [{"error_type": "invalid_json_root", "message": "Top-level JSON value must be an object."}]

    # Inject server-controlled metadata only if omitted, keeping strict schema validation on core fields
    candidate = dict(raw_dict)
    candidate.setdefault("disclaimer", DEFAULT_CLINICAL_DISCLAIMER)
    candidate["parse_mode"] = parse_mode
    candidate["repair_attempts"] = min(2, max(0, int(repair_attempts)))

    if conflicts:
        candidate["conflicts"] = list(conflicts)
        candidate["status"] = "conflict_flagged"
        candidate["requires_human_review"] = True
        if isinstance(candidate.get("confidence"), (int, float)) and not isinstance(candidate.get("confidence"), bool):
            candidate["confidence"] = min(float(candidate["confidence"]), float(base_confidence))
    else:
        candidate.setdefault("conflicts", [])
        if requires_human_review:
            candidate["requires_human_review"] = True

    if "patient_ids" not in candidate and expected_patient_ids is not None:
        candidate["patient_ids"] = list(expected_patient_ids)

    acl_errors = validate_clinical_output_acl(candidate, authorized_patient_ids=authorized_patient_ids)
    if acl_errors:
        return None, acl_errors

    try:
        validated = StructuredMedicalResponse.model_validate(candidate)
        return validated, []
    except ValidationError as exc:
        errs = [
            {
                "error_type": "pydantic_validation_error",
                "loc": ".".join(str(x) for x in e.get("loc", [])),
                "message": e.get("msg", "validation error"),
            }
            for e in exc.errors()
        ]
        return None, errs


def parse_and_validate_clinical_output(
    raw_text: str,
    *,
    expected_patient_ids: Optional[List[str]] = None,
    authorized_patient_ids: Optional[List[str]] = None,
    retrieved_documents: Optional[List[Dict[str, Any]]] = None,
    conflicts: Optional[List[Dict[str, Any]]] = None,
    llm_repair_fn: Optional[Callable[[str, List[Dict[str, Any]]], str]] = None,
    max_retries: int = 2,
    base_confidence: float = 0.9,
    requires_human_review: bool = False,
) -> Dict[str, Any]:
    """
    Parse, validate, repair (up to `max_retries=2`), or deterministically fall back.

    Returns `{structured_output, validation_errors, valid, used_fallback}`.
    """
    retry_cap = min(2, max(0, int(max_retries)))
    validation_errors: List[Dict[str, Any]] = []
    current_text = raw_text or ""
    repairs_tried = 0

    for attempt in range(retry_cap + 1):
        mode = "llm_structured" if attempt == 0 else "repaired_json"
        candidates = extract_json_candidates(current_text)
        parsed_obj: Optional[Dict[str, Any]] = None
        json_err_msg = ""

        for cand in candidates:
            try:
                loaded = json.loads(cand)
                if isinstance(loaded, dict):
                    parsed_obj = loaded
                    break
            except json.JSONDecodeError as exc:
                json_err_msg = f"JSONDecodeError at pos {exc.pos}: {exc.msg}"

        if parsed_obj is None:
            step_errs = [{
                "attempt": attempt,
                "error_type": "json_parse_error",
                "message": json_err_msg or "No valid JSON object found in LLM response.",
            }]
            validation_errors.extend(step_errs)
        else:
            model, schema_errs = _coerce_llm_payload(
                parsed_obj,
                expected_patient_ids=expected_patient_ids,
                authorized_patient_ids=authorized_patient_ids,
                retrieved_documents=retrieved_documents,
                conflicts=conflicts,
                parse_mode=mode,
                repair_attempts=attempt,
                requires_human_review=requires_human_review,
                base_confidence=base_confidence,
            )
            if model is not None:
                return {
                    "structured_output": model.model_dump(),
                    "validation_errors": validation_errors,
                    "valid": True,
                    "used_fallback": False,
                }
            for e in schema_errs:
                e["attempt"] = attempt
            validation_errors.extend(schema_errs)
            step_errs = schema_errs

        # Never burn repair LLM calls on patient ACL authorization breaches
        if any(e.get("error_type") == "unauthorized_patient_leak" for e in step_errs):
            break

        # Attempt targeted LLM repair if budget remains
        if attempt < retry_cap and llm_repair_fn is not None:
            repairs_tried += 1
            try:
                repaired_text = llm_repair_fn(current_text, step_errs)
                if repaired_text and repaired_text.strip():
                    current_text = repaired_text
                    continue
            except Exception as exc:
                validation_errors.append({
                    "attempt": attempt + 1,
                    "error_type": "repair_call_failed",
                    "message": f"{type(exc).__name__}: {exc}",
                })
                break
        elif attempt >= retry_cap or llm_repair_fn is None:
            break

    # Bounded retries exhausted or no repair function: deterministic grounded fallback
    fallback_dict = build_deterministic_fallback(
        expected_patient_ids=expected_patient_ids,
        authorized_patient_ids=authorized_patient_ids,
        retrieved_documents=retrieved_documents,
        conflicts=conflicts,
        base_confidence=min(base_confidence, 0.72),
        requires_human_review=requires_human_review,
        repair_attempts=repairs_tried,
        summary_hint=raw_text if not extract_json_candidates(raw_text) else "",
    )
    return {
        "structured_output": fallback_dict,
        "validation_errors": validation_errors,
        "valid": True,
        "used_fallback": True,
    }
