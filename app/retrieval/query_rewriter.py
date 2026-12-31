"""
Clinical Query Rewriter for Medical Hybrid RAG.

Translates informal, vague, or layman questions (e.g. "heart pumping percentage")
into precise, search-friendly medical queries ("left ventricular ejection fraction
(LVEF)") while preserving original intent and any patient identifiers.
"""
from __future__ import annotations

import re
from typing import Any, Dict, List, Tuple

_PATIENT_ID_RE = re.compile(r"\bSYN-\d{3}\b", re.IGNORECASE)

MEDICAL_ABBREVIATION_EXPANSIONS: Tuple[Tuple[re.Pattern, str], ...] = (
    (re.compile(r"\bhba1c\b", re.IGNORECASE), "glycated hemoglobin HbA1c"),
    (re.compile(r"\blfts?\b", re.IGNORECASE), "liver function test ALT alanine aminotransferase"),
    (re.compile(r"\balt\b", re.IGNORECASE), "ALT alanine aminotransferase"),
    (re.compile(r"\bcbc\b", re.IGNORECASE), "complete blood count hemoglobin white blood cell count platelets"),
    (re.compile(r"\bwbc\b", re.IGNORECASE), "white blood cell count neutrophils"),
    (re.compile(r"\begfr\b", re.IGNORECASE), "eGFR serum creatinine renal function"),
    (re.compile(r"\blvef\b", re.IGNORECASE), "left ventricular ejection fraction LVEF echocardiogram"),
    (re.compile(r"\bef\b", re.IGNORECASE), "left ventricular ejection fraction LVEF echocardiogram"),
    (re.compile(r"\bcrp\b", re.IGNORECASE), "CRP C-reactive protein inflammation marker"),
    (re.compile(r"\bspo2\b", re.IGNORECASE), "oxygen saturation room air"),
    (re.compile(r"\becg\b|\bekg\b", re.IGNORECASE), "12-lead ECG sinus rhythm T-wave"),
    (re.compile(r"\bcxr\b", re.IGNORECASE), "chest X-ray air-space opacity pleural effusion"),
    (re.compile(r"\bldl\b", re.IGNORECASE), "LDL cholesterol lipid profile"),
    (re.compile(r"\bhdl\b", re.IGNORECASE), "HDL cholesterol lipid profile"),
    (re.compile(r"\btroponin\b", re.IGNORECASE), "high-sensitivity troponin I"),
    (re.compile(r"\bbp\b", re.IGNORECASE), "blood pressure mmHg"),
    (re.compile(r"\bheart\s+pumping\s+percentage\b", re.IGNORECASE), "left ventricular ejection fraction LVEF echocardiogram"),
    (re.compile(r"\bkidney\s+function\b", re.IGNORECASE), "serum creatinine eGFR renal function"),
    (re.compile(r"\binflammation\s+marker\b", re.IGNORECASE), "CRP white blood cell count neutrophils"),
    (re.compile(r"\bsugar\s+(?:high|level|test)\b|\bis\s+sugar\s+high\b", re.IGNORECASE), "fasting plasma glucose HbA1c"),
)


def _strip_reasoning_tags(text: str) -> str:
    """Remove <think>...</think> blocks emitted by reasoning models."""
    cleaned = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL | re.IGNORECASE)
    return cleaned.strip()


def expand_medical_terms(query: str) -> Tuple[str, List[str]]:
    """Deterministically expand medical abbreviations and vague clinical phrases."""
    base = (query or "").strip()
    if not base:
        return base, []

    base_low = base.lower()
    additions: List[str] = []
    expanded_labels: List[str] = []
    for pattern, expansion in MEDICAL_ABBREVIATION_EXPANSIONS:
        if pattern.search(base):
            expanded_labels.append(expansion)
            for token in expansion.split():
                if token.lower() not in base_low and token not in additions:
                    additions.append(token)
    if not additions:
        return base, []
    return f"{base} {' '.join(additions)}".strip(), expanded_labels


def enforce_patient_id_guard(original_query: str, candidate_query: str) -> Tuple[str, List[str]]:
    """Preserve every SYN-XXX ID from *original_query* and strip drifted foreign SYN-XXX IDs."""
    orig_pids: List[str] = []
    for m in _PATIENT_ID_RE.findall(original_query or ""):
        up = m.upper()
        if up not in orig_pids:
            orig_pids.append(up)

    orig_set = set(orig_pids)

    def _replace_pid(match: re.Match) -> str:
        found = match.group(0).upper()
        return found if found in orig_set else ""

    guarded = _PATIENT_ID_RE.sub(_replace_pid, candidate_query or "")
    guarded = re.sub(r"\s{2,}", " ", guarded).strip()

    present = {m.upper() for m in _PATIENT_ID_RE.findall(guarded)}
    missing = [p for p in orig_pids if p not in present]
    if missing:
        guarded = f"{' '.join(missing)} {guarded}".strip()

    return guarded or (original_query or "").strip(), orig_pids


class QueryRewriter:
    """Rewrites informal user queries into clinical search terminology."""

    REWRITE_PROMPT = (
        "You are a clinical search query optimizer for a medical document RAG system.\n"
        "Rewrite the user's question into a concise, precise, search-friendly medical query "
        "using standard clinical terminology, lab test names, and abbreviations alongside "
        "relevant layman terms.\n\n"
        "Rules:\n"
        "1. Preserve the user's exact intent, scope, and any patient names, document IDs "
        "(e.g., SYN-001, SYN-002, SYN-003), or dates.\n"
        "2. Expand vague phrases into clinical equivalents (e.g., 'heart pumping percentage' -> "
        "'left ventricular ejection fraction (LVEF) echocardiogram', 'is sugar high' -> "
        "'elevated fasting plasma glucose HbA1c hyperglycemia', 'kidney function' -> "
        "'serum creatinine eGFR renal function', 'inflammation marker' -> 'CRP white blood cell count neutrophils').\n"
        "3. Do NOT answer the question or invent clinical facts.\n"
        "4. Return ONLY the rewritten search query as a single line of plain text with no quotes or preamble.\n\n"
        "Original Question: {query}\n"
        "Rewritten Medical Search Query:"
    )

    def __init__(self, llm=None):
        self.llm = llm

    def rewrite(self, query: str) -> Dict[str, Any]:
        """Rewrite *query* and return {'original_query', 'rewritten_query', ...} safely."""
        original = (query or "").strip()
        if not original:
            return {
                "original_query": query,
                "rewritten_query": query,
                "expanded_terms": [],
                "patient_ids_preserved": [],
            }

        det_expanded, expanded_labels = expand_medical_terms(original)
        if self.llm is None:
            guarded, preserved = enforce_patient_id_guard(original, det_expanded)
            return {
                "original_query": query,
                "rewritten_query": guarded,
                "expanded_terms": expanded_labels,
                "patient_ids_preserved": preserved,
            }

        prompt = self.REWRITE_PROMPT.format(query=original)
        try:
            try:
                raw = self.llm.generate(prompt, tier="fast", temperature=0.0, max_tokens=128)
            except TypeError:
                raw = self.llm.generate(prompt)
            cleaned = _strip_reasoning_tags(raw)
            # Take first non-empty line, strip surrounding quotes/bullets
            lines = [ln.strip().strip("\"'`") for ln in cleaned.splitlines() if ln.strip()]
            rewritten = lines[0] if lines else det_expanded
            # Strip common prefix labels if model added one
            rewritten = re.sub(
                r"^(rewritten(\s+medical)?(\s+search)?\s+query\s*:\s*)",
                "",
                rewritten,
                flags=re.IGNORECASE,
            ).strip().strip("\"'")
            if not rewritten:
                rewritten = det_expanded
            else:
                rewritten, extra_labels = expand_medical_terms(rewritten)
                for lbl in extra_labels:
                    if lbl not in expanded_labels:
                        expanded_labels.append(lbl)
        except Exception:
            rewritten = det_expanded

        guarded, preserved = enforce_patient_id_guard(original, rewritten)
        return {
            "original_query": query,
            "rewritten_query": guarded,
            "expanded_terms": expanded_labels,
            "patient_ids_preserved": preserved,
        }
