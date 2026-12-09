"""
Clinical Query Rewriter for Medical Hybrid RAG.

Translates informal, vague, or layman questions (e.g. "heart pumping percentage")
into precise, search-friendly medical queries ("left ventricular ejection fraction
(LVEF)") while preserving original intent and any patient identifiers.
"""
from __future__ import annotations

import re
from typing import Dict


def _strip_reasoning_tags(text: str) -> str:
    """Remove <think>...</think> blocks emitted by reasoning models."""
    cleaned = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL | re.IGNORECASE)
    return cleaned.strip()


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

    def rewrite(self, query: str) -> Dict[str, str]:
        """Rewrite *query* and return {'original_query', 'rewritten_query'}."""
        original = (query or "").strip()
        if not original or self.llm is None:
            return {
                "original_query": query,
                "rewritten_query": original or query,
            }

        prompt = self.REWRITE_PROMPT.format(query=original)
        try:
            raw = self.llm.generate(prompt)
            cleaned = _strip_reasoning_tags(raw)
            # Take first non-empty line, strip surrounding quotes/bullets
            lines = [ln.strip().strip("\"'`") for ln in cleaned.splitlines() if ln.strip()]
            rewritten = lines[0] if lines else original
            # Strip common prefix labels if model added one
            rewritten = re.sub(
                r"^(rewritten(\s+medical)?(\s+search)?\s+query\s*:\s*)",
                "",
                rewritten,
                flags=re.IGNORECASE,
            ).strip().strip("\"'")
            if not rewritten:
                rewritten = original
        except Exception:
            rewritten = original

        return {
            "original_query": query,
            "rewritten_query": rewritten,
        }
