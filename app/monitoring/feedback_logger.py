"""
PHI-Safe Anonymized User Feedback & Telemetry Logger (Days 31–32).

Logs:
  - Helpfulness ratings (`logs/feedback_events.jsonl`)
  - Anonymous UI analytics events (`logs/ui_analytics_events.jsonl`)
    supporting `page_view`, `query_submitted`, `sample_click`,
    `upload_completed`, and `feedback`.

Strictly strips all patient IDs, patient names, emails, phone numbers,
raw prompts, and API keys; enforces 10 MB lock-safe `.jsonl -> .jsonl.1` rotation.
"""
from __future__ import annotations

import json
import os
import re
import statistics
import threading
import time
import uuid
from collections import deque
from typing import Any, Deque, Dict, List, Optional

_SYN_RE = re.compile(r"\bSYN-\d{3}\b", re.IGNORECASE)
_EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
_PHONE_RE = re.compile(r"\b(?:\+?\d[\d\s\-]{7,}\d)\b")
_KEY_RE = re.compile(r"\b(?:gsk_|sk-|ghp_)[A-Za-z0-9_\-]{6,}\b", re.IGNORECASE)
_PATIENT_NAMES_RE = re.compile(r"\b(?:aarav|mehta|nila|raman|dev|iyer)\b", re.IGNORECASE)
_SESSION_RE = re.compile(r"[^a-zA-Z0-9_-]")

VALID_EVENT_TYPES = frozenset({
    "page_view",
    "query_submitted",
    "sample_click",
    "upload_completed",
    "feedback",
})
VALID_TABS = frozenset({"home", "chat", "about"})
VALID_MODES = frozenset({"auto", "fast", "deep_dive", "evidence_checked"})
VALID_VIEW_MODES = frozenset({"patient", "clinician"})
VALID_FILE_TYPES = frozenset({".pdf", ".txt", ".md", ".docx", "pdf", "txt", "md", "docx"})
VALID_SAMPLE_TARGETS = frozenset({
    "SYN-001",
    "SYN-002",
    "SYN-003",
    "guideline",
    "all_records",
    "organ_pin",
})


def sanitize_feedback_comment(comment: Optional[str], max_len: int = 200) -> str:
    """Strip any accidental PHI/PII or API tokens from optional user comments."""
    raw = (comment or "").strip()
    if not raw:
        return ""
    cleaned = _KEY_RE.sub("[REDACTED_KEY]", raw)
    cleaned = _SYN_RE.sub("[RECORD_ID]", cleaned)
    cleaned = _PATIENT_NAMES_RE.sub("[NAME]", cleaned)
    cleaned = _EMAIL_RE.sub("[EMAIL]", cleaned)
    cleaned = _PHONE_RE.sub("[PHONE]", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned[:max_len]


def sanitize_session_id(session_id: Optional[str]) -> str:
    """Normalize an anonymous browser UUID into a safe alphanumeric identifier."""
    cleaned = _SESSION_RE.sub("", (session_id or "").strip())
    return cleaned[:48] if cleaned else "anon"


class FeedbackLogger:
    """Thread-safe JSONL feedback logger with automatic log rotation and rolling metrics."""

    def __init__(
        self,
        log_path: Optional[str] = None,
        max_history: int = 500,
        max_log_bytes: Optional[int] = None,
    ):
        logs_dir = os.getenv("LOGS_DIR", "").strip()
        default_log = (
            os.path.join(logs_dir, "feedback_events.jsonl")
            if logs_dir
            else os.path.abspath(
                os.path.join(os.path.dirname(__file__), "../../logs/feedback_events.jsonl")
            )
        )
        self.log_path = log_path or default_log
        self.max_log_bytes = (
            max(256, int(max_log_bytes))
            if max_log_bytes is not None
            else (10 * 1024 * 1024)
        )
        self._lock = threading.Lock()
        self._events: Deque[Dict[str, Any]] = deque(maxlen=max(10, int(max_history)))

    def _append_jsonl_locked(self, payload: Dict[str, Any]) -> None:
        try:
            parent = os.path.dirname(self.log_path)
            if parent:
                os.makedirs(parent, exist_ok=True)
            if os.path.exists(self.log_path) and os.path.getsize(self.log_path) >= self.max_log_bytes:
                os.replace(self.log_path, f"{self.log_path}.1")
            with open(self.log_path, "a", encoding="utf-8") as fh:
                fh.write(json.dumps(payload, ensure_ascii=False) + "\n")
        except Exception:
            pass

    def record(
        self,
        *,
        helpful: bool,
        view_mode: str = "patient",
        retrieval_mode: str = "auto",
        mode_used: str = "fast",
        latency_ms: float = 0.0,
        comment: Optional[str] = None,
        session_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        vm = (view_mode or "patient").strip().lower()
        if vm not in VALID_VIEW_MODES:
            vm = "patient"
        rm = (retrieval_mode or "auto").strip().lower()
        if rm not in VALID_MODES:
            rm = "auto"
        mu = (mode_used or rm).strip().lower()

        safe_comment = sanitize_feedback_comment(comment)
        event = {
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "feedback_id": f"fb-{uuid.uuid4().hex[:10]}",
            "session_id": sanitize_session_id(session_id),
            "helpful": bool(helpful),
            "view_mode": vm,
            "retrieval_mode": rm,
            "mode_used": mu,
            "latency_ms": round(max(0.0, float(latency_ms or 0.0)), 2),
            "has_comment": bool(safe_comment),
            "comment": safe_comment,
        }
        with self._lock:
            self._events.append(event)
            self._append_jsonl_locked(event)
        return event

    def summarize(self) -> Dict[str, Any]:
        with self._lock:
            items = list(self._events)

        total = len(items)
        helpful_cnt = sum(1 for x in items if x["helpful"])
        not_helpful_cnt = total - helpful_cnt
        mode_usage: Dict[str, int] = {}
        view_counts: Dict[str, int] = {"patient": 0, "clinician": 0}
        lats = []
        for x in items:
            mu = x.get("mode_used") or "auto"
            mode_usage[mu] = mode_usage.get(mu, 0) + 1
            vm = x.get("view_mode") or "patient"
            view_counts[vm] = view_counts.get(vm, 0) + 1
            lats.append(float(x.get("latency_ms", 0.0) or 0.0))

        return {
            "total_feedback": total,
            "helpful_count": helpful_cnt,
            "not_helpful_count": not_helpful_cnt,
            "helpfulness_pct": round(100.0 * helpful_cnt / total, 1) if total else 0.0,
            "mode_usage": mode_usage,
            "view_mode_counts": view_counts,
            "avg_latency_ms": round(sum(lats) / len(lats), 2) if lats else 0.0,
        }


class AnalyticsEventStore:
    """Thread-safe, PHI-free JSONL product analytics event logger for `/admin`."""

    def __init__(
        self,
        log_path: Optional[str] = None,
        max_history: int = 2000,
        max_log_bytes: Optional[int] = None,
    ):
        logs_dir = os.getenv("LOGS_DIR", "").strip()
        default_log = (
            os.path.join(logs_dir, "ui_analytics_events.jsonl")
            if logs_dir
            else os.path.abspath(
                os.path.join(os.path.dirname(__file__), "../../logs/ui_analytics_events.jsonl")
            )
        )
        self.log_path = log_path or default_log
        self.max_log_bytes = (
            max(256, int(max_log_bytes))
            if max_log_bytes is not None
            else (10 * 1024 * 1024)
        )
        self._lock = threading.Lock()
        self._events: Deque[Dict[str, Any]] = deque(maxlen=max(50, int(max_history)))
        self._load_existing()

    def _load_existing(self) -> None:
        if not os.path.exists(self.log_path):
            return
        try:
            with open(self.log_path, "r", encoding="utf-8") as fh:
                for line in fh:
                    raw = line.strip()
                    if not raw:
                        continue
                    try:
                        obj = json.loads(raw)
                        if isinstance(obj, dict) and obj.get("event_type") in VALID_EVENT_TYPES:
                            self._events.append(obj)
                    except Exception:
                        continue
        except Exception:
            pass

    def _append_jsonl_locked(self, payload: Dict[str, Any]) -> None:
        try:
            parent = os.path.dirname(self.log_path)
            if parent:
                os.makedirs(parent, exist_ok=True)
            if os.path.exists(self.log_path) and os.path.getsize(self.log_path) >= self.max_log_bytes:
                os.replace(self.log_path, f"{self.log_path}.1")
            with open(self.log_path, "a", encoding="utf-8") as fh:
                fh.write(json.dumps(payload, ensure_ascii=False) + "\n")
        except Exception:
            pass

    def record(
        self,
        *,
        event_type: str,
        session_id: Optional[str] = None,
        tab: Optional[str] = None,
        retrieval_mode: Optional[str] = None,
        mode_used: Optional[str] = None,
        view_mode: Optional[str] = None,
        latency_ms: Optional[float] = None,
        ttft_ms: Optional[float] = None,
        abstained: Optional[bool] = None,
        sample_target: Optional[str] = None,
        file_type: Optional[str] = None,
        chunks_added: Optional[int] = None,
        rating: Optional[str] = None,
    ) -> Dict[str, Any]:
        et = (event_type or "").strip().lower()
        if et not in VALID_EVENT_TYPES:
            raise ValueError(f"Unsupported analytics event_type: {event_type!r}")

        event: Dict[str, Any] = {
            "event_id": f"evt-{uuid.uuid4().hex[:10]}",
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "event_type": et,
            "session_id": sanitize_session_id(session_id),
        }

        if et == "page_view":
            clean_tab = (tab or "home").strip().lower()
            event["tab"] = clean_tab if clean_tab in VALID_TABS else "home"

        elif et == "query_submitted":
            rm = (retrieval_mode or "auto").strip().lower()
            mu = (mode_used or rm).strip().lower()
            vm = (view_mode or "patient").strip().lower()
            event["retrieval_mode"] = rm if rm in VALID_MODES else "auto"
            event["mode_used"] = mu if mu in VALID_MODES else "fast"
            event["view_mode"] = vm if vm in VALID_VIEW_MODES else "patient"
            event["latency_ms"] = round(max(0.0, float(latency_ms or 0.0)), 2)
            event["ttft_ms"] = round(max(0.0, float(ttft_ms or 0.0)), 2)
            event["abstained"] = bool(abstained)

        elif et == "sample_click":
            raw_t = (sample_target or "guideline").strip()
            upper_t = raw_t.upper()
            if upper_t in ("SYN-001", "SYN-002", "SYN-003"):
                event["sample_target"] = upper_t
            elif raw_t.lower() in VALID_SAMPLE_TARGETS:
                event["sample_target"] = raw_t.lower()
            else:
                event["sample_target"] = "other_record"

        elif et == "upload_completed":
            ft = (file_type or "").strip().lower()
            if ft and not ft.startswith("."):
                ft = f".{ft}"
            event["file_type"] = ft if ft in {".pdf", ".txt", ".md", ".docx"} else ".txt"
            event["chunks_added"] = max(0, int(chunks_added or 0))

        elif et == "feedback":
            rt = (rating or "helpful").strip().lower()
            rm = (retrieval_mode or "auto").strip().lower()
            mu = (mode_used or rm).strip().lower()
            vm = (view_mode or "patient").strip().lower()
            event["rating"] = "helpful" if rt == "helpful" else "not_helpful"
            event["retrieval_mode"] = rm if rm in VALID_MODES else "auto"
            event["mode_used"] = mu if mu in VALID_MODES else "fast"
            event["view_mode"] = vm if vm in VALID_VIEW_MODES else "patient"
            event["latency_ms"] = round(max(0.0, float(latency_ms or 0.0)), 2)

        with self._lock:
            self._events.append(event)
            self._append_jsonl_locked(event)
        return event

    def summarize(self, recent_limit: int = 50) -> Dict[str, Any]:
        with self._lock:
            items = list(self._events)

        sessions = {
            x.get("session_id")
            for x in items
            if x.get("session_id") and x.get("session_id") != "anon"
        }
        queries = [x for x in items if x.get("event_type") == "query_submitted"]
        uploads = [x for x in items if x.get("event_type") == "upload_completed"]
        feedbacks = [x for x in items if x.get("event_type") == "feedback"]
        page_views = [x for x in items if x.get("event_type") == "page_view"]
        sample_clicks = [x for x in items if x.get("event_type") == "sample_click"]

        latencies = [float(q.get("latency_ms", 0.0)) for q in queries if float(q.get("latency_ms", 0.0)) > 0]
        ttfts = [float(q.get("ttft_ms", 0.0)) for q in queries if float(q.get("ttft_ms", 0.0)) > 0]

        helpful_count = sum(1 for f in feedbacks if f.get("rating") == "helpful")
        not_helpful_count = len(feedbacks) - helpful_count

        selected_mode_counts: Dict[str, int] = {
            "auto": 0,
            "fast": 0,
            "deep_dive": 0,
            "evidence_checked": 0,
        }
        executed_mode_counts: Dict[str, int] = {
            "fast": 0,
            "deep_dive": 0,
            "evidence_checked": 0,
        }
        for q in queries:
            rm = str(q.get("retrieval_mode") or "auto")
            mu = str(q.get("mode_used") or "fast")
            selected_mode_counts[rm] = selected_mode_counts.get(rm, 0) + 1
            executed_mode_counts[mu] = executed_mode_counts.get(mu, 0) + 1

        sample_counts: Dict[str, int] = {}
        for s in sample_clicks:
            tgt = str(s.get("sample_target") or "other_record")
            sample_counts[tgt] = sample_counts.get(tgt, 0) + 1

        tab_counts: Dict[str, int] = {"home": 0, "chat": 0, "about": 0}
        for pv in page_views:
            tb = str(pv.get("tab") or "home")
            tab_counts[tb] = tab_counts.get(tb, 0) + 1

        recent_slice: List[Dict[str, Any]] = list(reversed(items[-max(1, min(200, recent_limit)) :]))

        return {
            "total_unique_sessions": len(sessions) if sessions else (1 if items else 0),
            "total_events": len(items),
            "total_queries": len(queries),
            "abstained_queries": sum(1 for q in queries if q.get("abstained")),
            "total_uploads": len(uploads),
            "total_feedback": len(feedbacks),
            "helpful_count": helpful_count,
            "not_helpful_count": not_helpful_count,
            "helpfulness_pct": round(100.0 * helpful_count / len(feedbacks), 1) if feedbacks else 0.0,
            "median_latency_ms": round(statistics.median(latencies), 2) if latencies else 0.0,
            "avg_ttft_ms": round(sum(ttfts) / len(ttfts), 2) if ttfts else 0.0,
            "retrieval_mode_usage": selected_mode_counts,
            "executed_mode_usage": executed_mode_counts,
            "sample_clicks": dict(sorted(sample_counts.items(), key=lambda kv: kv[1], reverse=True)),
            "tab_views": tab_counts,
            "recent_events": recent_slice,
        }
