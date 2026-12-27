"""
Reliability, Validation, Retry, Timeout & Degraded Fallback Guards (Day 7).
"""
from __future__ import annotations

import asyncio
import random
import threading
import time
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FuturesTimeoutError
from typing import Any, Callable, Dict, List, Optional, Tuple, TypeVar

from retrieval.retrieval_config import MODE_ALIASES, VALID_RETRIEVAL_MODES

T = TypeVar("T")

TRANSIENT_ERROR_MARKERS = (
    "429",
    "rate limit",
    "ratelimit",
    "timeout",
    "timed out",
    "temporarily unavailable",
    "502",
    "503",
    "504",
    "connection",
)


class RAGValidationError(ValueError):
    """Structured validation error for malformed queries or retrieval options."""

    def __init__(self, message: str, field: str = "query", code: str = "INVALID_INPUT"):
        super().__init__(message)
        self.message = message
        self.field = field
        self.code = code

    def to_dict(self) -> Dict[str, str]:
        return {"error": self.code, "field": self.field, "message": self.message}


class RAGTimeoutError(TimeoutError):
    """Raised when retrieval or generation exceeds the configured SLA timeout."""


def validate_query(query: Any, max_length: int = 2000) -> str:
    """Validate and normalize an incoming clinical query."""
    if not isinstance(query, str):
        raise RAGValidationError("Query must be a string.", field="query", code="INVALID_TYPE")
    cleaned = query.strip()
    if not cleaned:
        raise RAGValidationError(
            "Query cannot be empty or whitespace-only.",
            field="query",
            code="EMPTY_QUERY",
        )
    if len(cleaned) > max_length:
        raise RAGValidationError(
            f"Query exceeds maximum length of {max_length} characters (got {len(cleaned)}).",
            field="query",
            code="QUERY_TOO_LONG",
        )
    return cleaned


def validate_retrieval_params(
    mode: Optional[str] = None,
    top_k: Optional[int] = None,
    min_relevance_threshold: Optional[float] = None,
) -> Tuple[Optional[str], Optional[int], Optional[float]]:
    """Validate retrieval mode, Top-K bounds, and relevance threshold."""
    norm_mode = None
    if mode is not None:
        m = mode.strip().lower()
        m = MODE_ALIASES.get(m, m)
        if m not in VALID_RETRIEVAL_MODES:
            raise RAGValidationError(
                f"Unsupported retrieval mode '{mode}'. Valid modes: {list(VALID_RETRIEVAL_MODES)}",
                field="mode",
                code="INVALID_MODE",
            )
        norm_mode = m

    norm_k = None
    if top_k is not None:
        if isinstance(top_k, bool) or not isinstance(top_k, int) or not (1 <= top_k <= 50):
            raise RAGValidationError(
                f"top_k must be an integer between 1 and 50 (got {top_k}).",
                field="top_k",
                code="INVALID_TOP_K",
            )
        norm_k = top_k

    norm_thresh = None
    if min_relevance_threshold is not None:
        try:
            t_val = float(min_relevance_threshold)
        except (TypeError, ValueError):
            raise RAGValidationError(
                "min_relevance_threshold must be a numeric value in [0.0, 1.0].",
                field="min_relevance_threshold",
                code="INVALID_THRESHOLD",
            )
        if not (0.0 <= t_val <= 1.0):
            raise RAGValidationError(
                f"min_relevance_threshold must be in [0.0, 1.0] (got {t_val}).",
                field="min_relevance_threshold",
                code="INVALID_THRESHOLD",
            )
        norm_thresh = t_val

    return norm_mode, norm_k, norm_thresh


def _is_transient(exc: Exception) -> bool:
    if isinstance(exc, (TimeoutError, ConnectionError, OSError, FuturesTimeoutError)):
        return True
    msg = str(exc).lower()
    return any(marker in msg for marker in TRANSIENT_ERROR_MARKERS)


def retry_with_backoff(
    fn: Callable[..., T],
    *args,
    max_retries: int = 2,
    base_delay: float = 0.5,
    max_delay: float = 8.0,
    **kwargs,
) -> T:
    """Execute *fn* synchronously with exponential backoff + jitter on transient errors."""
    last_exc: Optional[Exception] = None
    for attempt in range(max_retries + 1):
        try:
            return fn(*args, **kwargs)
        except Exception as exc:
            last_exc = exc
            if attempt >= max_retries or not _is_transient(exc):
                raise
            delay = min(max_delay, base_delay * (2 ** attempt)) + random.uniform(0.0, 0.25)
            time.sleep(delay)
    raise last_exc  # type: ignore[misc]


async def async_retry_with_backoff(
    coro_fn: Callable[..., Any],
    *args,
    max_retries: int = 2,
    base_delay: float = 0.5,
    max_delay: float = 8.0,
    **kwargs,
) -> Any:
    """Execute an async callable with exponential backoff + jitter on transient errors."""
    last_exc: Optional[Exception] = None
    for attempt in range(max_retries + 1):
        try:
            return await coro_fn(*args, **kwargs)
        except Exception as exc:
            last_exc = exc
            if attempt >= max_retries or not _is_transient(exc):
                raise
            delay = min(max_delay, base_delay * (2 ** attempt)) + random.uniform(0.0, 0.25)
            await asyncio.sleep(delay)
    raise last_exc  # type: ignore[misc]


_POOL_LOCK = threading.Lock()
_SHARED_TIMEOUT_POOL: Optional[ThreadPoolExecutor] = None


def _get_shared_executor() -> ThreadPoolExecutor:
    global _SHARED_TIMEOUT_POOL
    with _POOL_LOCK:
        if _SHARED_TIMEOUT_POOL is None or getattr(_SHARED_TIMEOUT_POOL, "_shutdown", False):
            _SHARED_TIMEOUT_POOL = ThreadPoolExecutor(
                max_workers=16,
                thread_name_prefix="rag_timeout",
            )
        return _SHARED_TIMEOUT_POOL


def shutdown_shared_executor(wait: bool = False) -> None:
    """Shutdown the bounded shared timeout threadpool cleanly during app teardown."""
    global _SHARED_TIMEOUT_POOL
    with _POOL_LOCK:
        if _SHARED_TIMEOUT_POOL is not None:
            _SHARED_TIMEOUT_POOL.shutdown(wait=wait, cancel_futures=True)
            _SHARED_TIMEOUT_POOL = None


def run_with_timeout(
    fn: Callable[..., T],
    timeout_s: Optional[float],
    *args,
    **kwargs,
) -> T:
    """Execute *fn* enforcing *timeout_s* (seconds) using a bounded shared threadpool."""
    if timeout_s is None or timeout_s <= 0:
        return fn(*args, **kwargs)
    pool = _get_shared_executor()
    future = pool.submit(fn, *args, **kwargs)
    try:
        return future.result(timeout=timeout_s)
    except FuturesTimeoutError as exc:
        future.cancel()
        raise RAGTimeoutError(f"Operation timed out after {timeout_s:.1f}s") from exc


def build_degraded_response(
    docs: List[Dict[str, Any]],
    error: Exception,
) -> str:
    """Return a safe degraded response without fabricating clinical facts."""
    if not docs:
        return (
            "The generation service is temporarily unavailable and no matching evidence chunks "
            "were retrieved. Please retry shortly."
        )
    excerpts = []
    for idx, d in enumerate(docs[:3], 1):
        src = d.get("document_id") or d.get("source", "source")
        snippet = (d.get("original_text") or d.get("text", "")).strip()[:260]
        excerpts.append(f"[{idx}] ({src}): {snippet}...")
    return (
        f"[Degraded Mode — LLM unavailable: {type(error).__name__}] "
        "Showing top verified evidence excerpts from the clinical corpus:\n\n"
        + "\n\n".join(excerpts)
    )
