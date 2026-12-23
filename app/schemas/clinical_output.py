"""
Strict Pydantic v2 Output Schemas for Reliable Clinical RAG Responses (Day 16).

Defines `CitationRecord`, `ClinicalFinding`, and `StructuredMedicalResponse` with
`extra="forbid"`, bounded confidence `[0.0, 1.0]`, bounded `repair_attempts` (`0..2`),
and strict abstention invariants (`findings=[]` when abstained or access-denied).
"""
from __future__ import annotations

import math
from typing import Any, Dict, List, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

DEFAULT_CLINICAL_DISCLAIMER = (
    "Informational AI synthesis based strictly on retrieved documents; "
    "not a substitute for clinical judgment or formal medical diagnosis."
)
ABSTENTION_MESSAGE = "Insufficient evidence found to answer this question."
ACCESS_DENIED_MESSAGE = (
    "Access denied: this question references a patient record outside the "
    "authorized patient scope for the current session."
)


def _check_unit_confidence(value: Any, field_name: str = "confidence") -> float:
    if isinstance(value, bool):
        raise ValueError(f"{field_name} must be a finite float in [0.0, 1.0], not bool")
    num = float(value)
    if not math.isfinite(num):
        raise ValueError(f"{field_name} must be finite")
    if num < 0.0 or num > 1.0:
        raise ValueError(f"{field_name} ({num}) must be within [0.0, 1.0]")
    return round(num, 4)


class CitationRecord(BaseModel):
    """Typed citation provenance for a clinical evidence source."""

    model_config = ConfigDict(extra="forbid")

    report_id: str = Field(..., min_length=1)
    section: str = Field(default="Clinical Record")
    source_type: Literal["dense", "bm25", "hybrid", "graph", "report"]
    excerpt_hash: str = Field(..., min_length=4)


class ClinicalFinding(BaseModel):
    """Individual clinical observation or biomarker grounded in retrieved records."""

    model_config = ConfigDict(extra="forbid")

    metric_or_topic: str = Field(..., min_length=1)
    value: str = Field(..., min_length=1)
    unit: Optional[str] = Field(default=None)
    patient_id: Optional[str] = Field(default=None)
    status: Literal["supported", "conflicted", "unverified"]
    confidence: float = Field(..., ge=0.0, le=1.0)

    @field_validator("confidence", mode="before")
    @classmethod
    def _validate_finding_confidence(cls, value: Any) -> float:
        return _check_unit_confidence(value, "finding.confidence")


class StructuredMedicalResponse(BaseModel):
    """Top-level schema-validated clinical RAG output contract."""

    model_config = ConfigDict(extra="forbid")

    status: Literal["ok", "abstained", "conflict_flagged", "access_denied"]
    patient_ids: List[str]
    summary: str = Field(..., min_length=1)
    findings: List[ClinicalFinding]
    citations: List[CitationRecord]
    missing_evidence: List[str]
    conflicts: List[Dict[str, Any]]
    confidence: float = Field(..., ge=0.0, le=1.0)
    requires_human_review: bool
    disclaimer: str = Field(default=DEFAULT_CLINICAL_DISCLAIMER, min_length=1)
    parse_mode: Literal[
        "llm_structured",
        "repaired_json",
        "deterministic_fallback",
        "short_circuit_abstention",
    ]
    repair_attempts: int = Field(default=0, ge=0, le=2)

    @field_validator("confidence", mode="before")
    @classmethod
    def _validate_overall_confidence(cls, value: Any) -> float:
        return _check_unit_confidence(value, "confidence")

    @field_validator("repair_attempts", mode="before")
    @classmethod
    def _validate_repair_attempts(cls, value: Any) -> int:
        if isinstance(value, bool):
            raise ValueError("repair_attempts must be an integer in 0..2, not bool")
        num = int(value)
        if num < 0 or num > 2:
            raise ValueError(f"repair_attempts ({num}) must be in [0, 2]")
        return num

    @model_validator(mode="after")
    def _enforce_clinical_invariants(self) -> "StructuredMedicalResponse":
        if self.status in ("abstained", "access_denied") and self.findings:
            raise ValueError(
                f"findings must be empty when status='{self.status}' (got {len(self.findings)} finding(s))"
            )
        if self.status == "conflict_flagged" and not self.requires_human_review:
            raise ValueError("requires_human_review must be True when status='conflict_flagged'")
        return self
