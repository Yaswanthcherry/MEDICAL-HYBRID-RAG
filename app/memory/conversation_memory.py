"""
Thread-Scoped Conversation Memory & Follow-Up Coreference Resolver (Day 12).

Features:
- Strict thread_id namespace isolation (e.g. `medical_session_001` vs `medical_session_002`).
- Helpers: `add_user_message`, `add_assistant_message`, `get_thread_history`, `clear_thread`.
- Follow-up resolution for clinical anaphora ("Is that value elevated?",
  "What was the patient's glucose level?", "Compare those two values.") while
  enforcing `authorized_patient_ids` access control without overriding permissions.
"""
from __future__ import annotations

import re
import threading
import time
from typing import Any, Dict, List, Optional, Tuple

_RECORD_ID_RE = re.compile(r"\bSYN-\d{3}\b", flags=re.IGNORECASE)

_PATIENT_NAME_ALIASES: Tuple[Tuple[str, str], ...] = (
    (r"\baarav(?:\s+mehta)?\b", "SYN-001"),
    (r"\bnila(?:\s+raman)?\b", "SYN-002"),
    (r"\bdev(?:\s+iyer)?\b", "SYN-003"),
)

_CLINICAL_TOPIC_PATTERNS: Tuple[Tuple[str, str], ...] = (
    (r"\bhba1c\b|\ba1c\b", "HbA1c"),
    (r"\bfasting\s+(?:plasma\s+)?glucose\b|\bglucose\b|\bsugar\b", "fasting plasma glucose"),
    (r"\blvef\b|\bejection\s+fraction\b|\bechocardiogram\b", "LVEF (echocardiogram)"),
    (r"\btroponin\b", "high-sensitivity troponin I"),
    (r"\bldl\b", "LDL cholesterol"),
    (r"\bhdl\b", "HDL cholesterol"),
    (r"\btotal\s+cholesterol\b|\bcholesterol\b", "cholesterol"),
    (r"\btriglycerides\b", "triglycerides"),
    (r"\bcreatinine\b", "creatinine"),
    (r"\begfr\b", "eGFR"),
    (r"\bcrp\b", "CRP"),
    (r"\boxygen\s+saturation\b|\bspo2\b", "oxygen saturation"),
    (r"\bblood\s+pressure\b", "blood pressure"),
    (r"\bsputum\s+culture\b|\bsputum\b", "sputum culture"),
    (r"\bangiography\b", "coronary angiography"),
    (r"\bsmoking\b", "smoking history"),
)

_PRONOUN_PATIENT_RE = re.compile(
    r"\b(?:the\s+patient(?:'s)?|that\s+patient(?:'s)?|this\s+patient(?:'s)?|his|her|their|them)\b",
    flags=re.IGNORECASE,
)
_PRONOUN_VALUE_RE = re.compile(
    r"\b(?:that\s+value|that\s+result|that\s+level|that\s+test|this\s+value|that\s+reading|is\s+it|was\s+it)\b",
    flags=re.IGNORECASE,
)
_COMPARE_PRIOR_RE = re.compile(
    r"\b(?:those\s+two(?:\s+values|\s+results|\s+measurements)?|both\s+(?:values|results|measurements)|them)\b",
    flags=re.IGNORECASE,
)


def extract_patient_ids(text: str) -> List[str]:
    """Extract canonical SYN-XXX identifiers mentioned directly or by fictional name."""
    found: List[str] = []
    seen = set()
    for m in _RECORD_ID_RE.findall(text or ""):
        pid = m.upper()
        if pid not in seen:
            seen.add(pid)
            found.append(pid)
    low = (text or "").lower()
    for pat, pid in _PATIENT_NAME_ALIASES:
        if re.search(pat, low) and pid not in seen:
            seen.add(pid)
            found.append(pid)
    return found


def extract_clinical_topics(text: str) -> List[str]:
    low = (text or "").lower()
    topics: List[str] = []
    for pat, label in _CLINICAL_TOPIC_PATTERNS:
        if re.search(pat, low) and label not in topics:
            topics.append(label)
    return topics


class ThreadConversationMemory:
    """Thread-safe, thread-isolated clinical conversation memory & coreference tracker."""

    def __init__(self, max_turns_per_thread: int = 30):
        self.max_turns_per_thread = max(4, int(max_turns_per_thread))
        self._lock = threading.RLock()
        self._threads: Dict[str, Dict[str, Any]] = {}

    def _ensure_thread(self, thread_id: str) -> Dict[str, Any]:
        tid = (thread_id or "default").strip() or "default"
        if tid not in self._threads:
            self._threads[tid] = {
                "thread_id": tid,
                "messages": [],
                "active_patient_ids": [],
                "recent_topics": [],
                "last_value_context": "",
            }
        return self._threads[tid]

    def add_user_message(
        self,
        thread_id: str,
        content: str,
        patient_ids: Optional[List[str]] = None,
    ) -> Dict[str, Any]:
        with self._lock:
            state = self._ensure_thread(thread_id)
            pids = list(patient_ids) if patient_ids is not None else extract_patient_ids(content)
            topics = extract_clinical_topics(content)
            entry = {
                "role": "user",
                "content": content,
                "patient_ids": pids,
                "topics": topics,
                "timestamp": time.time(),
            }
            state["messages"].append(entry)
            if len(state["messages"]) > self.max_turns_per_thread * 2:
                state["messages"] = state["messages"][-(self.max_turns_per_thread * 2) :]
            if pids:
                state["active_patient_ids"] = list(dict.fromkeys(pids))
            for t in topics:
                if t in state["recent_topics"]:
                    state["recent_topics"].remove(t)
                state["recent_topics"].append(t)
            state["recent_topics"] = state["recent_topics"][-8:]
            return entry

    def add_assistant_message(
        self,
        thread_id: str,
        content: str,
        patient_ids: Optional[List[str]] = None,
        topics: Optional[List[str]] = None,
    ) -> Dict[str, Any]:
        with self._lock:
            state = self._ensure_thread(thread_id)
            pids = list(patient_ids) if patient_ids is not None else extract_patient_ids(content)
            t_list = list(topics) if topics is not None else extract_clinical_topics(content)
            entry = {
                "role": "assistant",
                "content": content,
                "patient_ids": pids,
                "topics": t_list,
                "timestamp": time.time(),
            }
            state["messages"].append(entry)
            if len(state["messages"]) > self.max_turns_per_thread * 2:
                state["messages"] = state["messages"][-(self.max_turns_per_thread * 2) :]
            if pids:
                state["active_patient_ids"] = list(dict.fromkeys(pids))
            for t in t_list:
                if t in state["recent_topics"]:
                    state["recent_topics"].remove(t)
                state["recent_topics"].append(t)
            state["recent_topics"] = state["recent_topics"][-8:]
            if content and "insufficient evidence" not in content.lower():
                state["last_value_context"] = content.strip()[:300]
            return entry

    def get_thread_history(self, thread_id: str) -> List[Dict[str, Any]]:
        with self._lock:
            state = self._threads.get((thread_id or "default").strip() or "default")
            return [dict(m) for m in state["messages"]] if state else []

    def get_thread_snapshot(self, thread_id: str) -> Dict[str, Any]:
        with self._lock:
            tid = (thread_id or "default").strip() or "default"
            state = self._threads.get(tid)
            if not state:
                return {
                    "thread_id": tid,
                    "turn_count": 0,
                    "active_patient_ids": [],
                    "recent_topics": [],
                    "messages": [],
                }
            return {
                "thread_id": tid,
                "turn_count": len(state["messages"]),
                "active_patient_ids": list(state["active_patient_ids"]),
                "recent_topics": list(state["recent_topics"]),
                "messages": [dict(m) for m in state["messages"]],
            }

    def clear_thread(self, thread_id: str):
        with self._lock:
            tid = (thread_id or "default").strip() or "default"
            self._threads.pop(tid, None)

    def resolve_followup(
        self,
        thread_id: str,
        query: str,
        authorized_patient_ids: Optional[List[str]] = None,
    ) -> Dict[str, Any]:
        """Resolve anaphora/follow-ups strictly within *thread_id* and verify patient authorization."""
        raw_query = (query or "").strip()
        auth_norm = (
            [p.strip().upper() for p in authorized_patient_ids if p and p.strip()]
            if authorized_patient_ids is not None
            else None
        )
        explicit_pids = extract_patient_ids(raw_query)

        # Strict security gate: reject any explicit patient ID outside caller's authorization list
        if auth_norm is not None and explicit_pids:
            unauthorized = [p for p in explicit_pids if p not in auth_norm]
            if unauthorized:
                return {
                    "raw_query": raw_query,
                    "resolved_query": raw_query,
                    "coreference_applied": False,
                    "resolved_patient_ids": explicit_pids,
                    "resolved_topics": extract_clinical_topics(raw_query),
                    "access_denied": True,
                    "unauthorized_patient_ids": unauthorized,
                    "reason": (
                        f"Access denied: patient record(s) {unauthorized} are outside "
                        f"thread authorization scope {auth_norm}."
                    ),
                }

        with self._lock:
            snap = self.get_thread_snapshot(thread_id)
            prior_pids: List[str] = list(snap["active_patient_ids"])
            prior_topics: List[str] = list(snap["recent_topics"])
            last_ctx: str = ""
            if snap["messages"]:
                for m in reversed(snap["messages"]):
                    if m["role"] == "assistant":
                        last_ctx = (m.get("content") or "").strip()
                        break

        # Filter inherited prior patient IDs through authorization if provided
        if auth_norm is not None:
            prior_pids = [p for p in prior_pids if p in auth_norm]

        explicit_topics = extract_clinical_topics(raw_query)
        has_patient_pronoun = bool(_PRONOUN_PATIENT_RE.search(raw_query))
        has_value_pronoun = bool(_PRONOUN_VALUE_RE.search(raw_query))
        has_compare_prior = bool(_COMPARE_PRIOR_RE.search(raw_query))

        resolved_pids = list(explicit_pids)
        coref_notes: List[str] = []

        # Inherit prior patient ID in same thread when user uses anaphoric pronouns or value references
        if not resolved_pids and prior_pids and (has_patient_pronoun or has_value_pronoun or has_compare_prior):
            resolved_pids = list(prior_pids)
            coref_notes.append(f"patient={','.join(resolved_pids)}")

        # Wait: even without explicit pronoun words, follow-up questions like "Is it elevated?" match value_pronoun
        resolved_query = raw_query
        resolved_topics = list(explicit_topics)

        if has_compare_prior and len(prior_topics) >= 2:
            last_two = prior_topics[-2:]
            resolved_topics = last_two
            pid_prefix = f"For patient {', '.join(resolved_pids)}, " if resolved_pids else ""
            resolved_query = (
                f"{pid_prefix}compare the values, units, and laboratory reference ranges for "
                f"{last_two[0]} and {last_two[1]} ({raw_query})."
            )
            coref_notes.append(f"topics={last_two[0]} vs {last_two[1]}")
        elif (has_value_pronoun or (not explicit_topics and prior_topics and has_patient_pronoun)) and prior_topics:
            last_topic = prior_topics[-1]
            if last_topic not in resolved_topics:
                resolved_topics.append(last_topic)
            pid_prefix = f"For patient {', '.join(resolved_pids)}, " if resolved_pids else ""
            resolved_query = (
                f"{pid_prefix}regarding {last_topic}: {raw_query} "
                f"(Verify exact measurement and laboratory reference interval from the record.)"
            )
            coref_notes.append(f"topic={last_topic}")
        elif not explicit_pids and resolved_pids:
            # Patient pronoun resolved (e.g., "What was the patient's glucose level?" -> SYN-001)
            resolved_query = f"For patient {', '.join(resolved_pids)}: {raw_query}"

        return {
            "raw_query": raw_query,
            "resolved_query": resolved_query,
            "coreference_applied": bool(resolved_query != raw_query),
            "resolved_patient_ids": resolved_pids,
            "resolved_topics": resolved_topics,
            "prior_context_excerpt": last_ctx[:180],
            "access_denied": False,
            "unauthorized_patient_ids": [],
            "reason": (
                f"Resolved follow-up within thread '{thread_id}' ({'; '.join(coref_notes)})"
                if coref_notes
                else "No coreference expansion required."
            ),
        }


# Default module-level memory store for top-level helper functions
_DEFAULT_MEMORY = ThreadConversationMemory()


def add_user_message(
    thread_id: str,
    content: str,
    patient_ids: Optional[List[str]] = None,
    memory: Optional[ThreadConversationMemory] = None,
) -> Dict[str, Any]:
    store = memory or _DEFAULT_MEMORY
    return store.add_user_message(thread_id=thread_id, content=content, patient_ids=patient_ids)


def add_assistant_message(
    thread_id: str,
    content: str,
    patient_ids: Optional[List[str]] = None,
    topics: Optional[List[str]] = None,
    memory: Optional[ThreadConversationMemory] = None,
) -> Dict[str, Any]:
    store = memory or _DEFAULT_MEMORY
    return store.add_assistant_message(
        thread_id=thread_id,
        content=content,
        patient_ids=patient_ids,
        topics=topics,
    )
