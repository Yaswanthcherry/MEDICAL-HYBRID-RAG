"""
Clinical Query Router for Adaptive RAG (Day 8).

Classifies incoming user queries into four explicit routes:
- "general": non-medical conceptual / technical / conversational queries (bypass retrieval)
- "medical_record": targeted clinical/patient record lookup (Hybrid + RRF + Reranker + CRAG)
- "multi_hop": cross-patient or multi-record comparison/synthesis (Multi-Query + expanded pool + CRAG)
- "unknown": ambiguous/out-of-domain queries without clear clinical scope (safe Hybrid + CRAG abstention)

Safety invariant: any query referencing a patient ID, patient name, or clinical/medical
concept NEVER routes to "general", ensuring clinical claims are always grounded in documents.
"""
from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Literal, Optional, Tuple

from retrieval.query_rewriter import _strip_reasoning_tags

RouteType = Literal["general", "medical_record", "multi_hop", "unknown"]

_RECORD_ID_RE = re.compile(r"\bSYN-\d{3}\b", flags=re.IGNORECASE)

_PATIENT_NAME_ALIASES: Tuple[Tuple[str, str], ...] = (
    (r"\baarav(?:\s+mehta)?\b", "SYN-001"),
    (r"\bmehta\b", "SYN-001"),
    (r"\bnila(?:\s+raman)?\b", "SYN-002"),
    (r"\braman\b", "SYN-002"),
    (r"\bdev(?:\s+iyer)?\b", "SYN-003"),
    (r"\biyer\b", "SYN-003"),
)

_CLINICAL_KEYWORDS = (
    "patient",
    "medical",
    "clinical",
    "record",
    "report",
    "hospital",
    "admission",
    "discharge",
    "clinic",
    "assessment",
    "diagnosis",
    "diagnosed",
    "symptom",
    "symptoms",
    "vitals",
    "blood pressure",
    "bp",
    "pulse",
    "heart rate",
    "respiratory rate",
    "temperature",
    "fever",
    "bmi",
    "oxygen",
    "spo2",
    "saturation",
    "hba1c",
    "a1c",
    "glucose",
    "sugar",
    "diabetes",
    "cholesterol",
    "ldl",
    "hdl",
    "triglycerides",
    "lipid",
    "creatinine",
    "egfr",
    "kidney",
    "renal",
    "alt",
    "hemoglobin",
    "platelets",
    "wbc",
    "white blood",
    "neutrophils",
    "crp",
    "inflammation",
    "ecg",
    "ekg",
    "echocardiogram",
    "echo",
    "lvef",
    "ejection fraction",
    "troponin",
    "angiography",
    "angina",
    "coronary",
    "stress test",
    "mitral",
    "x-ray",
    "chest x-ray",
    "sputum",
    "culture",
    "gram stain",
    "haemophilus",
    "pneumonia",
    "respiratory",
    "breathlessness",
    "chest tightness",
    "chest pain",
    "cough",
    "medication",
    "medications",
    "prescribed",
    "atorvastatin",
    "amoxicillin",
    "paracetamol",
    "aspirin",
    "beta blocker",
    "smoking",
    "allergy",
    "allergies",
    "follow-up",
    "follow up",
    "dosage",
    "reference range",
    "lab",
    "labs",
    "laboratory",
    "treatment",
    "therapy",
    "hypertension",
    "asthma",
    "copd",
)

_MULTI_HOP_CUES = (
    "compare",
    "comparison",
    "compared",
    "versus",
    " vs ",
    "vs.",
    "difference between",
    "differences between",
    "between ",
    "across all",
    "all patients",
    "all three patients",
    "both patients",
    "all three",
    "which patient",
    "highest among",
    "lowest among",
    "who had higher",
    "who had lower",
)

_GENERAL_CONCEPT_PATTERNS = (
    r"\bwhat\s+is\s+rag\b",
    r"\bwhat\s+does\s+rag\s+stand\s+for\b",
    r"\bretrieval[-\s]augmented\s+generation\b",
    r"\bwhat\s+is\s+(?:bm25|faiss|rrf|reciprocal\s+rank\s+fusion|hyde|crag|corrective\s+rag|adaptive\s+rag)\b",
    r"\bhow\s+does\s+(?:rag|hybrid\s+search|bm25|faiss|reranking|cross-encoder|semantic\s+cache)\s+work\b",
    r"\bexplain\s+(?:rag|hybrid\s+search|vector\s+database|embeddings|cosine\s+similarity|llm|transformer)s?\b",
    r"\bwhat\s+is\s+(?:an?\s+llm|embedding|embeddings|vector\s+search|cosine\s+similarity|machine\s+learning|python|fastapi)\b",
    r"^(?:hi|hello|hey|good\s+(?:morning|afternoon|evening)|thanks|thank\s+you)[\s!?.]*$",
)


@dataclass
class RoutingDecision:
    """Structured query classification returned by QueryRouter."""

    route: RouteType
    confidence: float
    reason: str
    target_entities: List[str] = field(default_factory=list)
    classifier_source: str = "deterministic_rules"

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class QueryRouter:
    """Routes queries safely across general, single-record, multi-hop, and unknown paths."""

    LLM_ROUTE_PROMPT = (
        "Classify the user query into exactly ONE route:\n"
        "- general: general non-clinical question about AI, RAG, software, greetings, or definitions "
        "with NO request for patient records or medical facts.\n"
        "- medical_record: any question asking about medical facts, lab values, symptoms, "
        "diagnoses, medications, or a specific patient record.\n"
        "- multi_hop: comparing multiple patients, records, or synthesizing across multiple clinical documents.\n"
        "- unknown: completely unclear, off-topic, or unclassifiable.\n\n"
        "Respond strictly with JSON on one line: "
        '{"route": "...", "confidence": 0.0, "reason": "..."}\n\n'
        "Query: {query}\nJSON:"
    )

    def __init__(
        self,
        llm=None,
        use_llm_fallback: bool = True,
        confidence_threshold: float = 0.75,
    ):
        self.llm = llm
        self.use_llm_fallback = use_llm_fallback
        self.confidence_threshold = confidence_threshold

    @staticmethod
    def extract_target_entities(query: str) -> List[str]:
        """Extract normalized patient/record IDs (e.g., SYN-001) referenced in *query*."""
        text = query or ""
        found: List[str] = []
        seen = set()

        for match in _RECORD_ID_RE.findall(text):
            norm = match.upper()
            if norm not in seen:
                seen.add(norm)
                found.append(norm)

        lowered = text.lower()
        for pattern, canonical_id in _PATIENT_NAME_ALIASES:
            if re.search(pattern, lowered) and canonical_id not in seen:
                seen.add(canonical_id)
                found.append(canonical_id)

        return found

    @staticmethod
    def _find_clinical_signals(query: str) -> List[str]:
        q_lower = f" {(query or '').lower()} "
        hits: List[str] = []
        for kw in _CLINICAL_KEYWORDS:
            if re.search(rf"(?<![a-z0-9]){re.escape(kw)}(?![a-z0-9])", q_lower):
                hits.append(kw)
        return hits

    @staticmethod
    def _has_multi_hop_cue(query: str) -> bool:
        q_lower = f" {(query or '').lower()} "
        return any(cue in q_lower for cue in _MULTI_HOP_CUES)

    @staticmethod
    def _matches_general_concept(query: str) -> bool:
        q_lower = (query or "").strip().lower()
        return any(re.search(pat, q_lower) for pat in _GENERAL_CONCEPT_PATTERNS)

    def _classify_with_llm(self, query: str, entities: List[str]) -> Optional[RoutingDecision]:
        if self.llm is None:
            return None
        try:
            raw = self.llm.generate(self.LLM_ROUTE_PROMPT.format(query=query))
            cleaned = _strip_reasoning_tags(raw)
            m = re.search(r"\{.*\}", cleaned, flags=re.DOTALL)
            if not m:
                return None
            payload = json.loads(m.group(0))
            raw_route = str(payload.get("route", "unknown")).strip().lower()
            if raw_route not in ("general", "medical_record", "multi_hop", "unknown"):
                raw_route = "unknown"
            conf = float(payload.get("confidence", 0.7))
            conf = max(0.0, min(1.0, conf))
            reason = str(payload.get("reason", "LLM fallback routing classification."))
            return RoutingDecision(
                route=raw_route,  # type: ignore[arg-type]
                confidence=round(conf, 3),
                reason=reason,
                target_entities=entities,
                classifier_source="llm_fallback",
            )
        except Exception:
            return None

    def route(self, query: str) -> RoutingDecision:
        """Return a safe, structured RoutingDecision for *query*."""
        cleaned = (query or "").strip()
        if not cleaned:
            return RoutingDecision(
                route="unknown",
                confidence=1.0,
                reason="Empty query received.",
                target_entities=[],
                classifier_source="deterministic_rules",
            )

        entities = self.extract_target_entities(cleaned)
        clinical_signals = self._find_clinical_signals(cleaned)
        multi_hop_cue = self._has_multi_hop_cue(cleaned)
        has_any_clinical_context = bool(entities or clinical_signals)

        # 1. Multi-hop route: >=2 patient entities OR comparison/synthesis cues with clinical scope
        if len(entities) >= 2 or (multi_hop_cue and (has_any_clinical_context or "all" in cleaned.lower())):
            if has_any_clinical_context:
                return RoutingDecision(
                    route="multi_hop",
                    confidence=0.96 if len(entities) >= 2 else 0.90,
                    reason=(
                        f"Multi-record comparison detected (entities={entities or ['all_records']}, "
                        f"clinical_signals={clinical_signals[:4]})."
                    ),
                    target_entities=entities,
                    classifier_source="deterministic_rules",
                )

        # 2. Strict safety gate: any clinical signal or patient ID routes to medical_record (never general)
        if has_any_clinical_context:
            conf = 0.97 if entities else (0.90 if len(clinical_signals) >= 2 else 0.85)
            return RoutingDecision(
                route="medical_record",
                confidence=conf,
                reason=(
                    f"Clinical/patient query detected (entities={entities}, "
                    f"signals={clinical_signals[:4]})."
                ),
                target_entities=entities,
                classifier_source="deterministic_rules",
            )

        # 3. General conceptual / tech / greeting queries with ZERO clinical terms
        if self._matches_general_concept(cleaned):
            return RoutingDecision(
                route="general",
                confidence=0.95,
                reason="Non-medical conceptual/system query; safe to bypass clinical document retrieval.",
                target_entities=[],
                classifier_source="deterministic_rules",
            )

        # 4. Optional lightweight LLM fallback for ambiguous non-rule queries
        if self.use_llm_fallback and self.llm is not None:
            llm_decision = self._classify_with_llm(cleaned, entities)
            if llm_decision is not None:
                # Re-assert safety invariant just in case
                if llm_decision.route == "general" and (entities or clinical_signals):
                    llm_decision.route = "medical_record"
                    llm_decision.reason = "Safety override: clinical indicators present."
                return llm_decision

        # 5. Ambiguous / out-of-domain default
        return RoutingDecision(
            route="unknown",
            confidence=0.45,
            reason="No clear clinical entities, biomarkers, or general AI/RAG pattern matched.",
            target_entities=[],
            classifier_source="deterministic_rules",
        )
