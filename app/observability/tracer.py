"""
PHI-Safe Production LLMOps Request Tracer & Span Telemetry (Day 19).

Logs structured JSON-line span & request summary events to `logs/medical_llmops.jsonl`
reusing `RAGObservabilityLogger.hash_query` (SHA-256) so raw clinical text, patient
excerpts, full query strings, and API keys are NEVER persisted.

Supports optional, non-blocking OpenTelemetry and LangSmith hooks when explicitly
configured, with zero required external SaaS keys locally.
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

from monitoring.rag_logger import RAGObservabilityLogger
from rag.prompt import SYSTEM_PROMPT

CANONICAL_SPANS = (
    "query_rewrite",
    "hybrid_retrieval",
    "reranking",
    "llm_generation",
    "output_validation",
    "hitl_pause",
)

# Conservative USD pricing per 1M tokens for operational cost tracking
MODEL_PRICING_PER_1M_USD: Dict[str, Dict[str, float]] = {
    "qwen/qwen3.8-27b": {"input": 0.25, "output": 0.60},
    "qwen/qwen3-32b": {"input": 0.29, "output": 0.59},
    "llama-3.3-70b-versatile": {"input": 0.59, "output": 0.79},
    "llama-3.1-8b-instant": {"input": 0.05, "output": 0.08},
    "openai/gpt-oss-120b": {"input": 0.50, "output": 1.00},
    "openai/gpt-oss-20b": {"input": 0.15, "output": 0.40},
    "default": {"input": 0.25, "output": 0.60},
}


def compute_prompt_version(*prompts: str) -> str:
    """Compute a deterministic short prompt version tag across active templates."""
    blob = "\n---\n".join(p for p in prompts if p)
    digest = hashlib.sha256(blob.encode("utf-8")).hexdigest()[:8]
    return f"v19-{digest}"


PROMPT_VERSION = compute_prompt_version(SYSTEM_PROMPT, "StructuredMedicalResponse::v16")


def estimate_cost_usd(
    model: Optional[str],
    input_tokens: int,
    output_tokens: int,
) -> float:
    """Estimate USD inference cost cleanly from model name and token usage."""
    m_low = (model or "").strip().lower()
    rates = MODEL_PRICING_PER_1M_USD.get(m_low)
    if rates is None:
        for k, v in MODEL_PRICING_PER_1M_USD.items():
            if k != "default" and k.split("/")[-1] in m_low:
                rates = v
                break
    if rates is None:
        rates = MODEL_PRICING_PER_1M_USD["default"]

    in_cost = (max(0, int(input_tokens)) / 1_000_000.0) * rates["input"]
    out_cost = (max(0, int(output_tokens)) / 1_000_000.0) * rates["output"]
    return round(in_cost + out_cost, 8)


class RequestTracer:
    """Thread-safe PHI-safe JSONL tracer with optional OTel/LangSmith hooks."""

    def __init__(
        self,
        log_path: Optional[str] = None,
        max_history: int = 500,
        prompt_version: str = PROMPT_VERSION,
        max_log_bytes: Optional[int] = None,
    ):
        logs_dir = os.getenv("LOGS_DIR", "").strip()
        default_log = (
            os.path.join(logs_dir, "medical_llmops.jsonl")
            if logs_dir
            else os.path.abspath(
                os.path.join(os.path.dirname(__file__), "../../logs/medical_llmops.jsonl")
            )
        )
        self.log_path = log_path or default_log
        self.prompt_version = prompt_version
        self.max_log_bytes = max(256, int(max_log_bytes)) if max_log_bytes is not None else (10 * 1024 * 1024)
        self._lock = threading.RLock()
        self._spans: Deque[Dict[str, Any]] = deque(maxlen=max(50, max_history * 5))
        self._traces: Deque[Dict[str, Any]] = deque(maxlen=max(20, max_history))
        self._tool_events: Deque[Dict[str, Any]] = deque(maxlen=max(20, max_history))
        self._hooks_status = self._detect_optional_hooks()

    @staticmethod
    def _detect_optional_hooks() -> Dict[str, Any]:
        """Detect optional OpenTelemetry / LangSmith runtime availability without failing."""
        otel_enabled = os.getenv("OTEL_EXPORTER_OTLP_ENDPOINT") or os.getenv("OTEL_ENABLED", "").lower() == "true"
        langsmith_enabled = os.getenv("LANGCHAIN_TRACING_V2", "").lower() == "true" and bool(
            os.getenv("LANGSMITH_API_KEY") or os.getenv("LANGCHAIN_API_KEY")
        )
        otel_pkg = False
        try:
            import opentelemetry.trace  # type: ignore  # noqa: F401
            otel_pkg = True
        except Exception:
            otel_pkg = False
        return {
            "opentelemetry_sdk_present": otel_pkg,
            "opentelemetry_active": bool(otel_enabled and otel_pkg),
            "langsmith_active": bool(langsmith_enabled),
        }

    def hooks_status(self) -> Dict[str, Any]:
        return dict(self._hooks_status)

    def _append_jsonl(self, record: Dict[str, Any]) -> None:
        with self._lock:
            try:
                parent = os.path.dirname(self.log_path)
                if parent:
                    os.makedirs(parent, exist_ok=True)
                if os.path.exists(self.log_path) and os.path.getsize(self.log_path) >= self.max_log_bytes:
                    os.replace(self.log_path, f"{self.log_path}.1")
                with open(self.log_path, "a", encoding="utf-8") as fh:
                    fh.write(json.dumps(record, ensure_ascii=False) + "\n")
            except Exception:
                pass

    @staticmethod
    def _sanitize_patient_ids(patient_ids: Optional[List[str]]) -> List[str]:
        return [
            str(p).strip().upper()
            for p in (patient_ids or [])
            if isinstance(p, str) and str(p).strip()
        ]

    def emit_span(
        self,
        *,
        request_id: str,
        span_name: str,
        duration_ms: float,
        thread_id: str = "default",
        model: str = "unknown",
        prompt_version: Optional[str] = None,
        input_tokens: int = 0,
        output_tokens: int = 0,
        status: str = "ok",
        error_type: Optional[str] = None,
        patient_ids: Optional[List[str]] = None,
    ) -> Dict[str, Any]:
        """Record a single PHI-safe execution span to JSONL and in-memory buffer."""
        in_tok = max(0, int(input_tokens or 0))
        out_tok = max(0, int(output_tokens or 0))
        cost = estimate_cost_usd(model, in_tok, out_tok)
        rec = {
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "ts_epoch": round(time.time(), 4),
            "event_type": "span",
            "request_id": request_id,
            "trace_id": request_id,
            "thread_id": thread_id or "default",
            "prompt_version": prompt_version or self.prompt_version,
            "model": model or "none",
            "span_name": span_name,
            "duration_ms": round(max(0.0, float(duration_ms)), 2),
            "input_tokens": in_tok,
            "output_tokens": out_tok,
            "total_tokens": in_tok + out_tok,
            "estimated_cost_usd": cost,
            "patient_ids": self._sanitize_patient_ids(patient_ids),
            "status": status,
            "error_type": error_type,
        }
        with self._lock:
            self._spans.append(rec)
            self._append_jsonl(rec)
        return rec

    def emit_request_trace(
        self,
        *,
        request_id: Optional[str] = None,
        query: str,
        thread_id: str = "default",
        model: str = "unknown",
        prompt_version: Optional[str] = None,
        span_timings_ms: Optional[Dict[str, float]] = None,
        total_ms: float = 0.0,
        input_tokens: int = 0,
        output_tokens: int = 0,
        status: str = "ok",
        error_type: Optional[str] = None,
        parse_mode: Optional[str] = None,
        patient_ids: Optional[List[str]] = None,
        cache_hit: bool = False,
        chunks_count: int = 0,
        conflicts_count: int = 0,
        hitl_paused: bool = False,
        ttft_ms: Optional[float] = None,
        tokens_per_sec: Optional[float] = None,
        model_tier: Optional[str] = None,
        fallback_used: bool = False,
    ) -> Dict[str, Any]:
        """Record a PHI-safe end-to-end request trace (SHA-256 query hash, zero raw PHI)."""
        rid = request_id or uuid.uuid4().hex[:12]
        in_tok = max(0, int(input_tokens or 0))
        out_tok = max(0, int(output_tokens or 0))
        cost = estimate_cost_usd(model, in_tok, out_tok)
        clean_spans = {
            k: round(max(0.0, float(v)), 2)
            for k, v in (span_timings_ms or {}).items()
            if v is not None
        }

        trace_rec = {
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "ts_epoch": round(time.time(), 4),
            "event_type": "request_trace",
            "request_id": rid,
            "trace_id": rid,
            "thread_id": thread_id or "default",
            "query_hash": RAGObservabilityLogger.hash_query(query),
            "query_length": len(query or ""),
            "prompt_version": prompt_version or self.prompt_version,
            "model": model or "none",
            "span_timings_ms": clean_spans,
            "duration_ms": round(max(0.0, float(total_ms)), 2),
            "input_tokens": in_tok,
            "output_tokens": out_tok,
            "total_tokens": in_tok + out_tok,
            "estimated_cost_usd": cost,
            "status": status,
            "error_type": error_type,
            "parse_mode": parse_mode,
            "patient_ids": self._sanitize_patient_ids(patient_ids),
            "cache_hit": bool(cache_hit),
            "chunks_count": int(chunks_count),
            "conflicts_count": int(conflicts_count),
            "hitl_paused": bool(hitl_paused),
            "ttft_ms": round(float(ttft_ms), 2) if ttft_ms is not None else None,
            "tokens_per_sec": round(float(tokens_per_sec), 2) if tokens_per_sec is not None else None,
            "model_tier": model_tier,
            "fallback_used": bool(fallback_used),
        }

        with self._lock:
            self._traces.append(trace_rec)
            self._append_jsonl(trace_rec)

        return trace_rec

    def record_tool_event(
        self,
        *,
        tool_name: str,
        status: str,
        duration_ms: float,
        request_id: Optional[str] = None,
        error_type: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Record an MCP or retrieval tool invocation status for tool success tracking."""
        rec = {
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "ts_epoch": round(time.time(), 4),
            "event_type": "tool_call",
            "request_id": request_id or uuid.uuid4().hex[:12],
            "tool_name": tool_name,
            "status": status,
            "duration_ms": round(max(0.0, float(duration_ms)), 2),
            "error_type": error_type,
        }
        with self._lock:
            self._tool_events.append(rec)
            self._append_jsonl(rec)
        return rec

    def get_recent_traces(self, limit: int = 20) -> List[Dict[str, Any]]:
        n = max(1, min(200, int(limit)))
        with self._lock:
            items = list(self._traces)
        return list(reversed(items[-n:]))

    def get_recent_spans(self, limit: int = 50) -> List[Dict[str, Any]]:
        n = max(1, min(500, int(limit)))
        with self._lock:
            items = list(self._spans)
        return list(reversed(items[-n:]))

    def get_all_traces(self) -> List[Dict[str, Any]]:
        with self._lock:
            return list(self._traces)

    def get_all_tool_events(self) -> List[Dict[str, Any]]:
        with self._lock:
            return list(self._tool_events)
