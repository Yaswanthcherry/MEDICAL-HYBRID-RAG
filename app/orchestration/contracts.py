"""
Structured Agent Communication Contracts & Validation Ledger (Day 14).

Defines the Pydantic v2 `AgentMessageEnvelope` contract enforced between all
LangGraph orchestration nodes and subgraphs, along with `validate_envelope(...)`,
`build_envelope(...)`, and `CoordinationLedger` to catch schema violations,
out-of-range confidences, and unauthorized patient-ID leaks explicitly.
"""
from __future__ import annotations

import math
import re
import time
import uuid
from typing import Any, Dict, List, Literal, Optional, Tuple

from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator

_PATIENT_ID_RE = re.compile(r"\bSYN-\d{3}\b", re.IGNORECASE)

REQUIRED_ENVELOPE_FIELDS = (
    "agent_name",
    "task_id",
    "status",
    "result",
    "evidence",
    "errors",
    "confidence",
)


class EvidenceItem(BaseModel):
    """Typed evidence citation entry inside `AgentMessageEnvelope.evidence`."""

    model_config = ConfigDict(extra="allow")

    document_id: str = Field(default="")
    patient_id: str = Field(default="")
    report_id: str = Field(default="")
    section: str = Field(default="")
    relevance_score: float = Field(default=0.0, ge=0.0, le=1.0)
    source_type: str = Field(default="hybrid")
    report_exists: bool = Field(default=False)
    excerpt_verified: bool = Field(default=True)


class AgentMessageEnvelope(BaseModel):
    """Strict Pydantic v2 contract for inter-agent message passing."""

    model_config = ConfigDict(extra="forbid")

    agent_name: str = Field(..., min_length=1)
    task_id: str = Field(..., min_length=1)
    status: Literal["ok", "partial", "failed", "abstained"]
    result: Dict[str, Any]
    evidence: List[Dict[str, Any]]
    errors: List[Dict[str, Any]]
    confidence: float = Field(..., ge=0.0, le=1.0)
    timestamp_ms: float = Field(default_factory=lambda: round(time.time() * 1000.0, 2))
    correlation_id: str = Field(default_factory=lambda: uuid.uuid4().hex[:12])

    @field_validator("confidence", mode="before")
    @classmethod
    def _validate_confidence_strict(cls, value: Any) -> float:
        if isinstance(value, bool):
            raise ValueError("confidence must be a float in [0.0, 1.0], not bool")
        num = float(value)
        if not math.isfinite(num):
            raise ValueError("confidence must be finite")
        if num < 0.0 or num > 1.0:
            raise ValueError(f"confidence {num} is out of bounds [0.0, 1.0]")
        return round(num, 4)

    @field_validator("evidence")
    @classmethod
    def _validate_and_normalize_evidence(cls, items: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        normalized: List[Dict[str, Any]] = []
        for idx, item in enumerate(items):
            if not isinstance(item, dict):
                raise ValueError(f"evidence[{idx}] must be a dictionary")
            doc_id = str(item.get("document_id") or "")
            raw_pid = str(item.get("patient_id") or "").strip().upper()
            if not raw_pid:
                match = _PATIENT_ID_RE.search(doc_id)
                raw_pid = match.group(0).upper() if match else ""
            raw_score = item.get("relevance_score", item.get("rerank_prob", item.get("rrf_norm_score", 0.0)))
            try:
                rel_score = float(raw_score if raw_score is not None else 0.0)
            except (TypeError, ValueError):
                rel_score = 0.0
            rel_score = max(0.0, min(1.0, rel_score)) if math.isfinite(rel_score) else 0.0
            src_type = str(
                item.get("source_type")
                or item.get("retrieval_method")
                or item.get("source")
                or "hybrid"
            )
            ev_obj = EvidenceItem(
                document_id=doc_id,
                patient_id=raw_pid,
                section=str(item.get("section") or ""),
                relevance_score=round(rel_score, 4),
                source_type=src_type,
                **{
                    k: v
                    for k, v in item.items()
                    if k not in {"document_id", "patient_id", "section", "relevance_score", "source_type"}
                },
            )
            normalized.append(ev_obj.model_dump())
        return normalized


def _extract_payload_patient_ids(payload: Dict[str, Any]) -> List[str]:
    """Collect explicit patient IDs referenced in result or evidence items."""
    found: List[str] = []

    def _add(pid: str) -> None:
        up = pid.strip().upper()
        if up and up not in found:
            found.append(up)

    res = payload.get("result")
    if isinstance(res, dict):
        single = res.get("patient_id")
        if isinstance(single, str):
            for m in _PATIENT_ID_RE.findall(single):
                _add(m)
        many = res.get("patient_ids")
        if isinstance(many, list):
            for p in many:
                if isinstance(p, str):
                    for m in _PATIENT_ID_RE.findall(p):
                        _add(m)

    ev = payload.get("evidence")
    if isinstance(ev, list):
        for item in ev:
            if not isinstance(item, dict):
                continue
            for key in ("patient_id", "document_id"):
                val = item.get(key)
                if isinstance(val, str):
                    for m in _PATIENT_ID_RE.findall(val):
                        _add(m)
    return found


def validate_envelope(
    payload: Dict[str, Any],
    authorized_patient_ids: Optional[List[str]] = None,
    strict: bool = False,
) -> Tuple[Optional[Dict[str, Any]], List[Dict[str, Any]]]:
    """
    Validate an inter-agent payload against `AgentMessageEnvelope` and patient ACL.

    Returns `(validated_dict_or_None, contract_violations)` without mutating corrupted
    state silently. If `strict=True`, raises `ValueError` on any violation.
    """
    violations: List[Dict[str, Any]] = []
    if not isinstance(payload, dict):
        v = {
            "agent_name": "unknown",
            "violation_type": "invalid_payload_type",
            "message": f"Expected dict payload, got {type(payload).__name__}",
        }
        if strict:
            raise ValueError(v["message"])
        return None, [v]

    missing = [f for f in REQUIRED_ENVELOPE_FIELDS if f not in payload]
    if missing:
        violations.append({
            "agent_name": str(payload.get("agent_name") or "unknown"),
            "violation_type": "missing_required_fields",
            "missing_fields": missing,
            "message": f"Envelope missing required fields: {', '.join(missing)}",
        })

    # Validate patient authorization if scoped
    auth_set = {
        p.strip().upper()
        for p in (authorized_patient_ids or [])
        if isinstance(p, str) and p.strip()
    }
    if auth_set:
        referenced = _extract_payload_patient_ids(payload)
        unauthorized = [p for p in referenced if p not in auth_set]
        if unauthorized:
            violations.append({
                "agent_name": str(payload.get("agent_name") or "unknown"),
                "violation_type": "unauthorized_patient_leak",
                "unauthorized_patient_ids": unauthorized,
                "authorized_patient_ids": sorted(auth_set),
                "message": (
                    f"Envelope contains unauthorized patient IDs {unauthorized} "
                    f"(allowed: {sorted(auth_set)})"
                ),
            })

    if violations:
        if strict:
            raise ValueError("; ".join(v["message"] for v in violations))
        return None, violations

    try:
        envelope = AgentMessageEnvelope.model_validate(payload)
        return envelope.model_dump(), []
    except ValidationError as exc:
        err_msgs = [f"{'.'.join(str(x) for x in e['loc'])}: {e['msg']}" for e in exc.errors()]
        v = {
            "agent_name": str(payload.get("agent_name") or "unknown"),
            "violation_type": "schema_validation_error",
            "details": err_msgs,
            "message": "; ".join(err_msgs),
        }
        if strict:
            raise ValueError(v["message"]) from exc
        return None, [v]


def build_envelope(
    agent_name: str,
    task_id: str,
    status: Literal["ok", "partial", "failed", "abstained"],
    result: Dict[str, Any],
    evidence: Optional[List[Dict[str, Any]]] = None,
    errors: Optional[List[Dict[str, Any]]] = None,
    confidence: float = 1.0,
    correlation_id: Optional[str] = None,
    authorized_patient_ids: Optional[List[str]] = None,
) -> Tuple[Optional[Dict[str, Any]], List[Dict[str, Any]]]:
    """Construct and validate an `AgentMessageEnvelope` dictionary."""
    raw = {
        "agent_name": agent_name,
        "task_id": task_id,
        "status": status,
        "result": dict(result or {}),
        "evidence": [dict(e) for e in (evidence or [])],
        "errors": [dict(e) for e in (errors or [])],
        "confidence": float(confidence) if not isinstance(confidence, bool) else confidence,
        "timestamp_ms": round(time.time() * 1000.0, 2),
        "correlation_id": correlation_id or uuid.uuid4().hex[:12],
    }
    return validate_envelope(raw, authorized_patient_ids=authorized_patient_ids, strict=False)


class CoordinationLedger:
    """Tracks validated agent envelopes, rejects malformed payloads, and summarizes status."""

    def __init__(self, authorized_patient_ids: Optional[List[str]] = None):
        self.authorized_patient_ids = list(authorized_patient_ids or [])
        self.envelopes: List[Dict[str, Any]] = []
        self.violations: List[Dict[str, Any]] = []

    def record(
        self,
        payload: Dict[str, Any],
        authorized_patient_ids: Optional[List[str]] = None,
    ) -> Dict[str, Any]:
        scope = authorized_patient_ids if authorized_patient_ids is not None else self.authorized_patient_ids
        valid_env, viols = validate_envelope(payload, authorized_patient_ids=scope, strict=False)
        if valid_env is not None:
            self.envelopes.append(valid_env)
        if viols:
            self.violations.extend(viols)
        return {
            "valid": valid_env is not None and not viols,
            "envelope": valid_env,
            "violations": viols,
        }

    @staticmethod
    def summarize(
        envelopes: List[Dict[str, Any]],
        node_errors: Optional[List[Dict[str, Any]]] = None,
        conflicts_detected: Optional[List[Dict[str, Any]]] = None,
        contract_violations: Optional[List[Dict[str, Any]]] = None,
        evidence_sufficient: bool = True,
        access_denied: bool = False,
    ) -> Dict[str, Any]:
        """Compute deterministic coordination status and effective confidence."""
        envs = list(envelopes or [])
        errs = list(node_errors or [])
        conflicts = list(conflicts_detected or [])
        viols = list(contract_violations or [])

        statuses = [e.get("status", "ok") for e in envs]
        confs = [float(e.get("confidence", 1.0)) for e in envs if e.get("confidence") is not None]
        base_conf = min(confs) if confs else 0.0

        has_partial_or_failure = bool(errs) or any(s in ("partial", "failed") for s in statuses) or bool(viols)
        has_abstain = access_denied or (not evidence_sufficient) or ("abstained" in statuses and not evidence_sufficient)

        if conflicts:
            coord_status = "conflict_flagged"
        elif has_abstain:
            coord_status = "abstained"
        elif has_partial_or_failure:
            coord_status = "degraded_partial"
        else:
            coord_status = "complete"

        if conflicts:
            penalty = sum(float(c.get("confidence_penalty", 0.25)) for c in conflicts)
            base_conf = max(0.05, round(base_conf - penalty, 4))
        elif has_partial_or_failure and envs:
            base_conf = max(0.1, round(base_conf * 0.85, 4))

        return {
            "coordination_status": coord_status,
            "effective_confidence": round(max(0.0, min(1.0, base_conf)), 4),
            "envelope_count": len(envs),
            "partial_failure_detected": has_partial_or_failure,
            "conflict_count": len(conflicts),
            "violation_count": len(viols),
        }


def verify_grounded_evidence(
    evidence_docs: Optional[List[Dict[str, Any]]],
    *,
    structured_output: Optional[Dict[str, Any]] = None,
    authorized_patient_ids: Optional[List[str]] = None,
    known_report_ids: Optional[List[str]] = None,
) -> Dict[str, Any]:
    """Verify EvidenceItem provenance, ACL isolation, chunk-to-report coherence, and numerics."""
    auth_set = (
        {p.strip().upper() for p in authorized_patient_ids if isinstance(p, str) and p.strip()}
        if authorized_patient_ids
        else None
    )
    known_set = (
        {r.strip().upper() for r in known_report_ids if isinstance(r, str) and r.strip()}
        if known_report_ids
        else None
    )

    validated_items: List[Dict[str, Any]] = []
    acl_violations: List[Dict[str, Any]] = []
    mismatches: List[Dict[str, Any]] = []
    corpus_texts: List[str] = []

    for idx, doc in enumerate(evidence_docs or []):
        if not isinstance(doc, dict):
            continue
        raw_doc_id = str(doc.get("document_id") or doc.get("patient_id") or "").strip().upper()
        matched_pids = [m.upper() for m in _PATIENT_ID_RE.findall(raw_doc_id)]
        report_id = matched_pids[0] if matched_pids else raw_doc_id
        txt = str(doc.get("original_text") or doc.get("text") or "").strip()
        corpus_texts.append(txt.lower())
        text_pids = {m.upper() for m in _PATIENT_ID_RE.findall(txt)}

        report_exists = bool(raw_doc_id and txt)
        if known_set is not None and matched_pids:
            report_exists = report_exists and any(p in known_set for p in matched_pids)
            if not report_exists:
                mismatches.append({
                    "index": idx,
                    "type": "unknown_report_id",
                    "report_id": report_id,
                })

        if auth_set is not None and matched_pids and not set(matched_pids).issubset(auth_set):
            acl_violations.append({
                "index": idx,
                "report_id": report_id,
                "authorized_patient_ids": sorted(auth_set),
            })
        elif auth_set is not None and not matched_pids and text_pids and not text_pids.issubset(auth_set):
            acl_violations.append({
                "index": idx,
                "report_id": report_id or "UNANNOTATED",
                "text_patient_ids": sorted(text_pids),
            })

        # Single-patient chunk must not contain foreign single-patient report content without its own ID
        excerpt_ok = True
        if len(matched_pids) == 1 and text_pids:
            claimed = matched_pids[0]
            if claimed not in text_pids and any(tp != claimed for tp in text_pids):
                excerpt_ok = False
                mismatches.append({
                    "index": idx,
                    "type": "chunk_report_id_mismatch",
                    "claimed_report_id": claimed,
                    "text_patient_ids": sorted(text_pids),
                })

        raw_score = doc.get("relevance_score", doc.get("rerank_prob", doc.get("rrf_norm_score", 0.0)))
        try:
            rel_score = max(0.0, min(1.0, float(raw_score if raw_score is not None else 0.0)))
        except (TypeError, ValueError):
            rel_score = 0.0

        ev_item = EvidenceItem(
            document_id=raw_doc_id,
            patient_id=matched_pids[0] if len(matched_pids) == 1 else "",
            report_id=report_id,
            section=str(doc.get("section") or ""),
            relevance_score=round(rel_score, 4),
            source_type=str(doc.get("source_type") or doc.get("retrieval_method") or "hybrid"),
            report_exists=report_exists,
            excerpt_verified=excerpt_ok,
        )
        validated_items.append(ev_item.model_dump())

    # Check numeric grounding and citation report provenance of structured output
    combined_corpus = "\n".join(corpus_texts)
    if isinstance(structured_output, dict):
        if known_set is not None:
            for c_idx, cit in enumerate(structured_output.get("citations") or []):
                if not isinstance(cit, dict):
                    continue
                cit_rid = str(cit.get("report_id") or "").strip().upper()
                cit_pids = [m.upper() for m in _PATIENT_ID_RE.findall(cit_rid)]
                target_rid = cit_pids[0] if cit_pids else cit_rid
                if target_rid and target_rid not in known_set:
                    mismatches.append({
                        "index": c_idx,
                        "type": "unknown_report_id",
                        "report_id": target_rid,
                    })
        for f_idx, f in enumerate(structured_output.get("findings") or []):
            if not isinstance(f, dict):
                continue
            val = str(f.get("value") or "").strip()
            nums = re.findall(r"\d+(?:\.\d+)?", val)
            for num in nums:
                if not re.search(rf"(?<![\d.]){re.escape(num)}(?![\d.])", combined_corpus):
                    mismatches.append({
                        "index": f_idx,
                        "type": "numeric_value_ungrounded",
                        "metric": f.get("metric_or_topic"),
                        "value": val,
                        "missing_numeric": num,
                    })

    verified = (len(acl_violations) == 0) and (len(mismatches) == 0) and (
        bool(validated_items) or not evidence_docs
    )
    return {
        "verified": verified,
        "items_checked": len(validated_items),
        "validated_items": validated_items,
        "acl_violations": acl_violations,
        "mismatches": mismatches,
    }
