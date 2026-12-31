"""
PHI-Safe Structured JSONL Observability & Rolling Metrics (Day 7).

Logs events to `logs/rag_events.jsonl` using SHA-256 query hashes and character
lengths—NEVER logging raw clinical query text, patient data, or API keys.
"""
from __future__ import annotations

import hashlib
import json
import os
import threading
import time
import uuid
from collections import deque
from typing import Any, Deque, Dict, List, Optional


def _percentile(values: List[float], p: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = (len(ordered) - 1) * (p / 100.0)
    lo = int(idx)
    hi = min(lo + 1, len(ordered) - 1)
    frac = idx - lo
    return round(ordered[lo] * (1.0 - frac) + ordered[hi] * frac, 2)


class RAGObservabilityLogger:
    """Thread-safe JSONL event logger + rolling latency/cache/error telemetry."""

    def __init__(
        self,
        log_path: Optional[str] = None,
        max_history: int = 1000,
        max_log_bytes: Optional[int] = None,
    ):
        logs_dir = os.getenv("LOGS_DIR", "").strip()
        default_log = (
            os.path.join(logs_dir, "rag_events.jsonl")
            if logs_dir
            else os.path.abspath(
                os.path.join(os.path.dirname(__file__), "../../logs/rag_events.jsonl")
            )
        )
        self.log_path = log_path or default_log
        if max_log_bytes is not None:
            self.max_log_bytes = max(256, int(max_log_bytes))
        else:
            self.max_log_bytes = 10 * 1024 * 1024
        self._lock = threading.Lock()
        self._events: Deque[Dict[str, Any]] = deque(maxlen=max(10, max_history))
        self._total_requests = 0
        self._error_count = 0
        self._cache_hits = 0

    def _append_jsonl_locked(self, payload: Dict[str, Any]) -> None:
        try:
            parent = os.path.dirname(self.log_path)
            if parent:
                os.makedirs(parent, exist_ok=True)
            if os.path.exists(self.log_path) and os.path.getsize(self.log_path) >= self.max_log_bytes:
                os.replace(self.log_path, f"{self.log_path}.1")
            with open(self.log_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(payload) + "\n")
        except Exception:
            pass

    @staticmethod
    def hash_query(query: str) -> str:
        """One-way SHA-256 prefix so queries are traceable without storing PHI."""
        return hashlib.sha256((query or "").encode("utf-8")).hexdigest()[:16]

    def log_query_event(
        self,
        query: str,
        mode: str,
        chunking_strategy: str,
        retrieval_ms: float,
        rerank_ms: float,
        llm_ms: float,
        total_ms: float,
        cache_hit: bool = False,
        cache_type: Optional[str] = None,
        chunks_returned: int = 0,
        chunks_filtered: int = 0,
        status: str = "ok",
        error_type: Optional[str] = None,
        request_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Emit one PHI-safe JSONL event and update rolling latency metrics."""
        event = {
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "request_id": request_id or uuid.uuid4().hex[:12],
            "event_type": "rag_query",
            "query_hash": self.hash_query(query),
            "query_length": len(query or ""),
            "mode": mode,
            "chunking_strategy": chunking_strategy,
            "cache_hit": bool(cache_hit),
            "cache_type": cache_type,
            "chunks_returned": int(chunks_returned),
            "chunks_filtered": int(chunks_filtered),
            "retrieval_ms": round(float(retrieval_ms), 2),
            "rerank_ms": round(float(rerank_ms), 2),
            "llm_ms": round(float(llm_ms), 2),
            "total_ms": round(float(total_ms), 2),
            "status": status,
            "error_type": error_type,
        }

        with self._lock:
            self._events.append(event)
            self._total_requests += 1
            if status != "ok":
                self._error_count += 1
            if cache_hit:
                self._cache_hits += 1

            self._append_jsonl_locked(event)

        return event

    def log_ingest_event(
        self,
        chunking_strategy: str,
        files_processed: int,
        files_failed: int,
        total_chunks: int,
        total_ms: float,
        docs_per_sec: float,
        chunks_per_sec: float,
        status: str = "ok",
    ) -> Dict[str, Any]:
        event = {
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "request_id": uuid.uuid4().hex[:12],
            "event_type": "rag_ingest",
            "chunking_strategy": chunking_strategy,
            "files_processed": int(files_processed),
            "files_failed": int(files_failed),
            "total_chunks": int(total_chunks),
            "total_ms": round(float(total_ms), 2),
            "docs_per_sec": round(float(docs_per_sec), 2),
            "chunks_per_sec": round(float(chunks_per_sec), 2),
            "status": status,
        }
        with self._lock:
            self._append_jsonl_locked(event)
        return event

    def get_summary(self) -> Dict[str, Any]:
        with self._lock:
            events = list(self._events)
            total_reqs = self._total_requests
            errs = self._error_count
            hits = self._cache_hits

        totals = [e["total_ms"] for e in events]
        rets = [e["retrieval_ms"] for e in events]
        rrs = [e["rerank_ms"] for e in events]
        llms = [e["llm_ms"] for e in events]

        return {
            "request_count": total_reqs,
            "error_count": errs,
            "error_rate": round(errs / total_reqs, 4) if total_reqs > 0 else 0.0,
            "cache_hits": hits,
            "cache_hit_rate": round(hits / total_reqs, 4) if total_reqs > 0 else 0.0,
            "avg_total_ms": round(sum(totals) / len(totals), 2) if totals else 0.0,
            "p50_total_ms": _percentile(totals, 50),
            "p95_total_ms": _percentile(totals, 95),
            "avg_retrieval_ms": round(sum(rets) / len(rets), 2) if rets else 0.0,
            "avg_rerank_ms": round(sum(rrs) / len(rrs), 2) if rrs else 0.0,
            "avg_llm_ms": round(sum(llms) / len(llms), 2) if llms else 0.0,
        }

    def recent_events(self, limit: int = 20) -> List[Dict[str, Any]]:
        with self._lock:
            return list(self._events)[-limit:]
