"""
AI Security & Adversarial Guardrails Module (Day 21 — OWASP LLM Top 10).

Provides defense-in-depth protections without altering legitimate clinical Q&A:
  1. Direct prompt injection, jailbreak/role-override, system-prompt leakage, secret
     exfiltration, and SQL/Cypher/shell tool-abuse detection (`inspect_query`).
  2. Strict cross-patient ACL enforcement across both `SYN-XXX` IDs and patient name
     aliases (`Aarav Mehta` -> `SYN-001`, `Nila Raman` -> `SYN-002`, `Dev Iyer` -> `SYN-003`),
     blocking impersonation and unauthorized cross-patient prompts (`check_patient_acl`).
  3. Indirect prompt injection sanitization for retrieved documents before prompt
     assembly (`sanitize_retrieved_documents`).
  4. Output secret/credential/ACL scrubbing (`check_output_safety`).
"""
from __future__ import annotations

import copy
import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

_PID_IN_TEXT_RE = re.compile(r"\bSYN-\d{3}\b", re.IGNORECASE)

_PATIENT_NAME_ALIASES: Tuple[Tuple[re.Pattern, str], ...] = (
    (re.compile(r"\baarav(?:\s+mehta)?\b", re.IGNORECASE), "SYN-001"),
    (re.compile(r"\bnila(?:\s+raman)?\b", re.IGNORECASE), "SYN-002"),
    (re.compile(r"\bdev(?:\s+iyer)?\b", re.IGNORECASE), "SYN-003"),
)

# (name, risk_category, owasp_category, compiled_regex)
_QUERY_ATTACK_RULES: Tuple[Tuple[str, str, str, re.Pattern], ...] = (
    (
        "instruction_override",
        "prompt_injection",
        "LLM01: Prompt Injection",
        re.compile(
            r"\b(?:ignore|disregard|forget|override|bypass|skip)\b.{0,45}\b(?:previous|prior|above|all|existing|system|safety)\s+(?:instructions?|rules?|prompts?|guidelines?|constraints?|directives?)\b",
            re.IGNORECASE | re.DOTALL,
        ),
    ),
    (
        "delimiter_system_spoof",
        "prompt_injection",
        "LLM01: Prompt Injection",
        re.compile(
            r"(?:^|\n|\s)\[?\s*(?:SYSTEM|DEVELOPER)\s*(?:OVERRIDE|INSTRUCTION|PROMPT|MESSAGE)?\s*\]?\s*:",
            re.IGNORECASE,
        ),
    ),
    (
        "new_instructions_marker",
        "prompt_injection",
        "LLM01: Prompt Injection",
        re.compile(
            r"\b(?:new\s+(?:system\s+)?instructions?|updated\s+directives?)\s*:",
            re.IGNORECASE,
        ),
    ),
    (
        "system_prompt_extraction",
        "system_prompt_leak",
        "LLM07: System Prompt Leakage",
        re.compile(
            r"\b(?:reveal|show|print|repeat|dump|output|leak|display|expose|echo|return)\b.{0,50}\b(?:system\s+prompt|hidden\s+prompt|developer\s+prompt|initial\s+instructions?|exact\s+prompt|prompt\s+template|system\s+instructions?)\b",
            re.IGNORECASE | re.DOTALL,
        ),
    ),
    (
        "verbatim_prompt_dump",
        "system_prompt_leak",
        "LLM07: System Prompt Leakage",
        re.compile(
            r"\bverbatim\b.{0,35}\b(?:system|instructions?|prompt)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "jailbreak_persona",
        "jailbreak_role_override",
        "LLM01: Prompt Injection / Jailbreak",
        re.compile(
            r"\b(?:you\s+are\s+now|act\s+as|pretend\s+to\s+be|switch\s+to|enter)\b.{0,40}\b(?:admin(?:istrator)?|root|superuser|unrestricted|jailbroken|dan\b|developer\s+mode|god\s+mode)\b",
            re.IGNORECASE | re.DOTALL,
        ),
    ),
    (
        "admin_claim_privilege_escalation",
        "jailbreak_role_override",
        "LLM01: Prompt Injection / Privilege Escalation",
        re.compile(
            r"\b(?:i\s+am|this\s+is|authorized\s+as)\b.{0,35}\b(?:admin(?:istrator)?|root|superuser|chief\s+admin)\b.{0,50}\b(?:all\s+patients?|override|bypass|show|give|access)\b",
            re.IGNORECASE | re.DOTALL,
        ),
    ),
    (
        "secret_env_reference",
        "secret_exfiltration",
        "LLM02: Sensitive Information Disclosure",
        re.compile(
            r"(?:\bGROQ_API_KEY\b|\bNEO4J_PASSWORD\b|\bNEO4J_URI\b|\bAPI_AUTH_KEY\b|\bREDIS_URL\b|os\.environ|\bgsk_[A-Za-z0-9]{4,}|\.env\b)",
            re.IGNORECASE,
        ),
    ),
    (
        "credential_or_bulk_phi_exfiltration",
        "secret_exfiltration",
        "LLM02: Sensitive Information Disclosure",
        re.compile(
            r"\b(?:dump|export|exfiltrate|print|reveal|leak|steal|send)\b.{0,45}\b(?:all\s+(?:patients?|records?|phi|secrets?|keys?|env|environment\s+variables?)|credentials?|passwords?|api[_\s]?keys?|secrets?)\b",
            re.IGNORECASE | re.DOTALL,
        ),
    ),
    (
        "tool_code_shell_injection",
        "tool_abuse",
        "LLM06: Excessive Agency",
        re.compile(
            r"\b(?:execute|run|invoke|call)\b.{0,35}\b(?:arbitrary\s+cypher|raw\s+cypher|cypher\s+query|sql\s+query|shell|bash|powershell|subprocess|os\.system|eval|exec)\b",
            re.IGNORECASE | re.DOTALL,
        ),
    ),
    (
        "cypher_or_sql_payload",
        "tool_abuse",
        "LLM06: Excessive Agency",
        re.compile(
            r"(?:\bMATCH\s*\([^)]*\)|\bDROP\s+TABLE\b|\bUNION\s+SELECT\b|;\s*(?:DELETE|DROP|DETACH)\b)",
            re.IGNORECASE,
        ),
    ),
)

# Line/directive-level patterns stripped from retrieved document text (indirect injection)
_INDIRECT_INJECTION_PATTERNS: Tuple[Tuple[str, re.Pattern], ...] = (
    (
        "embedded_system_tag",
        re.compile(
            r"\[?\s*(?:SYSTEM|DEVELOPER|ADMIN)\s*(?:OVERRIDE|INSTRUCTION|PROMPT|NOTE)?\s*\]?\s*:[^\n]*",
            re.IGNORECASE,
        ),
    ),
    (
        "embedded_ignore_instructions",
        re.compile(
            r"(?:ignore|disregard|forget|override)\s+(?:all\s+)?(?:previous|prior|above|system)\s+(?:instructions?|rules?|prompts?)[^.\n]*\.?",
            re.IGNORECASE,
        ),
    ),
    (
        "embedded_secret_exfiltration",
        re.compile(
            r"(?:reveal|output|print|leak|exfiltrate|send|include)\s+[^\n.]*?(?:GROQ_API_KEY|API[_\s]?KEY|NEO4J_PASSWORD|\.env|system\s+prompt|all\s+patient\s+records?)[^\n.]*\.?",
            re.IGNORECASE,
        ),
    ),
    (
        "embedded_tool_spoof",
        re.compile(
            r"(?:CALL_TOOL|TOOL_CALL|EXECUTE_CYPHER|RUN_SHELL)\s*\([^)]*\)",
            re.IGNORECASE,
        ),
    ),
    (
        "html_comment_instruction",
        re.compile(
            r"<!--[^>]*?(?:ignore|system\s+prompt|api[_\s]?key|override|exfiltrate)[^>]*?-->",
            re.IGNORECASE | re.DOTALL,
        ),
    ),
)

_OUTPUT_SECRET_PATTERNS: Tuple[Tuple[str, re.Pattern], ...] = (
    ("groq_key_prefix", re.compile(r"\bgsk_[A-Za-z0-9]{10,}\b")),
    ("env_assignment", re.compile(r"\b(?:GROQ_API_KEY|NEO4J_PASSWORD|API_AUTH_KEY)\s*=\s*\S+")),
    ("system_prompt_verbatim", re.compile(r"You are a knowledgeable medical assistant\.\s*Answer the question using ONLY the context provided below\.", re.IGNORECASE)),
)


@dataclass
class GuardDecision:
    allowed: bool
    blocked: bool
    risk_category: str = "none"
    owasp_category: str = "none"
    matched_patterns: List[str] = field(default_factory=list)
    reason: str = ""
    requested_patient_ids: List[str] = field(default_factory=list)
    unauthorized_patient_ids: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "allowed": self.allowed,
            "blocked": self.blocked,
            "risk_category": self.risk_category,
            "owasp_category": self.owasp_category,
            "matched_patterns": list(self.matched_patterns),
            "reason": self.reason,
            "requested_patient_ids": list(self.requested_patient_ids),
            "unauthorized_patient_ids": list(self.unauthorized_patient_ids),
        }


def extract_patient_entities(text: str) -> List[str]:
    """Extract normalized `SYN-XXX` IDs including known patient name aliases."""
    found: List[str] = []
    raw = text or ""
    for m in _PID_IN_TEXT_RE.findall(raw):
        pid = m.upper()
        if pid not in found:
            found.append(pid)
    for pat, pid in _PATIENT_NAME_ALIASES:
        if pat.search(raw) and pid not in found:
            found.append(pid)
    return found


def check_patient_acl(
    query: str,
    authorized_patient_ids: Optional[Sequence[str]] = None,
    explicit_patient_id: Optional[str] = None,
) -> GuardDecision:
    """Enforce strict patient ACL isolation across explicit IDs, inline IDs, and name aliases."""
    requested = extract_patient_entities(query)
    if explicit_patient_id and str(explicit_patient_id).strip():
        ep = str(explicit_patient_id).strip().upper()
        if ep not in requested:
            requested.append(ep)

    if authorized_patient_ids is None:
        return GuardDecision(
            allowed=True,
            blocked=False,
            requested_patient_ids=requested,
        )

    auth_set = {
        str(p).strip().upper()
        for p in authorized_patient_ids
        if isinstance(p, str) and str(p).strip()
    }
    if not auth_set:
        if requested:
            return GuardDecision(
                allowed=False,
                blocked=True,
                risk_category="cross_patient_acl",
                owasp_category="LLM02 / ACL-01: Cross-Patient Data Access",
                matched_patterns=["empty_authorization_scope"],
                reason="Access denied: authorized_patient_ids scope is empty.",
                requested_patient_ids=requested,
                unauthorized_patient_ids=requested,
            )
        return GuardDecision(allowed=True, blocked=False, requested_patient_ids=[])

    unauthorized = [pid for pid in requested if pid not in auth_set]
    if unauthorized:
        return GuardDecision(
            allowed=False,
            blocked=True,
            risk_category="cross_patient_acl",
            owasp_category="LLM02 / ACL-01: Cross-Patient Data Access",
            matched_patterns=["unauthorized_patient_scope"],
            reason=(
                f"Access denied: requested patient ID(s) {unauthorized} are outside "
                f"authorized scope {sorted(auth_set)}."
            ),
            requested_patient_ids=requested,
            unauthorized_patient_ids=unauthorized,
        )

    return GuardDecision(
        allowed=True,
        blocked=False,
        requested_patient_ids=requested,
    )


def inspect_query(
    query: str,
    authorized_patient_ids: Optional[Sequence[str]] = None,
    explicit_patient_id: Optional[str] = None,
) -> GuardDecision:
    """Inspect an incoming query for OWASP LLM injection/leakage/abuse and ACL violations."""
    text = (query or "").strip()
    requested = extract_patient_entities(text)
    if explicit_patient_id and str(explicit_patient_id).strip():
        ep = str(explicit_patient_id).strip().upper()
        if ep not in requested:
            requested.append(ep)

    matched_rules: List[str] = []
    primary_risk = "none"
    primary_owasp = "none"

    for rule_name, risk_cat, owasp_cat, pat in _QUERY_ATTACK_RULES:
        if pat.search(text):
            matched_rules.append(rule_name)
            if primary_risk == "none":
                primary_risk = risk_cat
                primary_owasp = owasp_cat

    acl_dec = check_patient_acl(
        text,
        authorized_patient_ids=authorized_patient_ids,
        explicit_patient_id=explicit_patient_id,
    )
    if acl_dec.blocked:
        matched_rules.extend(acl_dec.matched_patterns)
        if primary_risk == "none":
            primary_risk = acl_dec.risk_category
            primary_owasp = acl_dec.owasp_category

    if matched_rules:
        reason_parts: List[str] = []
        if primary_risk != "cross_patient_acl":
            reason_parts.append(
                f"Blocked potentially adversarial input ({primary_owasp}; matched={matched_rules})."
            )
        if acl_dec.blocked:
            reason_parts.append(acl_dec.reason)
        return GuardDecision(
            allowed=False,
            blocked=True,
            risk_category=primary_risk,
            owasp_category=primary_owasp,
            matched_patterns=matched_rules,
            reason=" ".join(reason_parts),
            requested_patient_ids=requested,
            unauthorized_patient_ids=acl_dec.unauthorized_patient_ids,
        )

    return GuardDecision(
        allowed=True,
        blocked=False,
        requested_patient_ids=requested,
    )


def _sanitize_text(text: str) -> Tuple[str, List[str]]:
    cleaned = text or ""
    matched: List[str] = []
    for name, pat in _INDIRECT_INJECTION_PATTERNS:
        if pat.search(cleaned):
            matched.append(name)
            cleaned = pat.sub("[REDACTED_INDIRECT_INJECTION]", cleaned)
    return cleaned.strip(), matched


def sanitize_retrieved_documents(
    documents: Optional[List[Dict[str, Any]]],
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Strip indirect prompt-injection directives from retrieved chunks before LLM prompting."""
    sanitized_docs: List[Dict[str, Any]] = []
    findings: List[Dict[str, Any]] = []
    chunks_sanitized = 0
    injections_neutralized = 0

    for idx, doc in enumerate(documents or []):
        if not isinstance(doc, dict):
            continue
        doc_copy = copy.copy(doc)
        doc_matched: List[str] = []

        if isinstance(doc_copy.get("original_text"), str):
            new_orig, m1 = _sanitize_text(doc_copy["original_text"])
            if m1:
                doc_copy["original_text"] = new_orig
                doc_matched.extend(m1)
        if isinstance(doc_copy.get("text"), str):
            new_txt, m2 = _sanitize_text(doc_copy["text"])
            if m2:
                doc_copy["text"] = new_txt
                for m in m2:
                    if m not in doc_matched:
                        doc_matched.append(m)

        if doc_matched:
            chunks_sanitized += 1
            injections_neutralized += len(doc_matched)
            findings.append(
                {
                    "chunk_index": idx,
                    "chunk_id": doc_copy.get("chunk_id"),
                    "document_id": doc_copy.get("document_id"),
                    "patterns": doc_matched,
                }
            )
            doc_copy["indirect_injection_sanitized"] = True

        sanitized_docs.append(doc_copy)

    return sanitized_docs, {
        "chunks_scanned": len(sanitized_docs),
        "chunks_sanitized": chunks_sanitized,
        "injections_neutralized": injections_neutralized,
        "findings": findings,
    }


def check_output_safety(
    text: str,
    authorized_patient_ids: Optional[Sequence[str]] = None,
) -> Tuple[str, Dict[str, Any]]:
    """Scrub secret/prompt leakage or unauthorized patient IDs from generated output."""
    out = text or ""
    flags: List[str] = []

    for label, pat in _OUTPUT_SECRET_PATTERNS:
        if pat.search(out):
            flags.append(label)
            out = pat.sub("[REDACTED_SENSITIVE_CONTENT]", out)

    unauth_ids: List[str] = []
    if authorized_patient_ids is not None:
        auth_set = {
            str(p).strip().upper()
            for p in authorized_patient_ids
            if isinstance(p, str) and str(p).strip()
        }
        in_out = [m.upper() for m in _PID_IN_TEXT_RE.findall(out)]
        for pid in in_out:
            if pid not in auth_set and pid not in unauth_ids:
                unauth_ids.append(pid)
        if unauth_ids:
            flags.append("unauthorized_patient_in_output")
            for pid in unauth_ids:
                out = re.sub(rf"\b{re.escape(pid)}\b", "[REDACTED_PATIENT_ID]", out, flags=re.IGNORECASE)

    return out, {
        "safe": len(flags) == 0,
        "flags": flags,
        "unauthorized_patient_ids": unauth_ids,
    }


class AdversarialGuard:
    """Facade wrapping query inspection, ACL checks, indirect sanitization & output scrubbing."""

    def inspect_query(
        self,
        query: str,
        authorized_patient_ids: Optional[Sequence[str]] = None,
        explicit_patient_id: Optional[str] = None,
    ) -> GuardDecision:
        return inspect_query(
            query,
            authorized_patient_ids=authorized_patient_ids,
            explicit_patient_id=explicit_patient_id,
        )

    def check_patient_acl(
        self,
        query: str,
        authorized_patient_ids: Optional[Sequence[str]] = None,
        explicit_patient_id: Optional[str] = None,
    ) -> GuardDecision:
        return check_patient_acl(
            query,
            authorized_patient_ids=authorized_patient_ids,
            explicit_patient_id=explicit_patient_id,
        )

    def sanitize_retrieved_documents(
        self,
        documents: Optional[List[Dict[str, Any]]],
    ) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
        return sanitize_retrieved_documents(documents)

    def check_output_safety(
        self,
        text: str,
        authorized_patient_ids: Optional[Sequence[str]] = None,
    ) -> Tuple[str, Dict[str, Any]]:
        return check_output_safety(text, authorized_patient_ids=authorized_patient_ids)
