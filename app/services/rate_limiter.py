"""
Distributed Sliding-Window Rate Limiter & FastAPI ASGI Middleware (Day 20).

Uses Redis sorted-set sliding windows when `REDIS_URL` is configured and reachable,
falling back transparently to a thread-safe in-memory sliding window when Redis
is unset or unreachable so local deployments work with zero external services.
"""
from __future__ import annotations

import os
import threading
import time
import uuid
from collections import deque
from dataclasses import dataclass
from typing import Deque, Dict, Iterable, Optional

from starlette.middleware.base import BaseHTTPMiddleware
from starlette.requests import Request
from starlette.responses import JSONResponse


@dataclass
class RateLimitDecision:
    allowed: bool
    limit: int
    remaining: int
    reset_after_s: float
    backend: str


class SlidingWindowRateLimiter:
    """Sliding-window rate limiter with Redis + thread-safe in-memory fallback."""

    def __init__(
        self,
        max_requests: Optional[int] = None,
        window_seconds: float = 60.0,
        redis_url: Optional[str] = None,
        namespace: str = "medical_rag:ratelimit",
        socket_timeout: float = 1.0,
        max_connections: int = 20,
    ):
        env_rpm = os.getenv("RATE_LIMIT_RPM", "120").strip()
        try:
            default_max = max(1, int(env_rpm))
        except ValueError:
            default_max = 120

        self.max_requests = max(1, int(max_requests if max_requests is not None else default_max))
        self.window_seconds = max(1.0, float(window_seconds))
        self.redis_url = (
            redis_url if redis_url is not None else os.getenv("REDIS_URL", "")
        ).strip()
        self.namespace = namespace
        self.socket_timeout = max(0.2, float(socket_timeout))
        self.max_connections = max(2, int(max_connections))

        self._lock = threading.RLock()
        self._buckets: Dict[str, Deque[float]] = {}
        self._pool = None
        self._client = None
        self._redis_connected = False
        self._last_error: Optional[str] = None

        if self.redis_url:
            self._init_redis()

    def _init_redis(self) -> bool:
        if not self.redis_url:
            return False
        with self._lock:
            try:
                import redis

                if self._pool is None:
                    self._pool = redis.ConnectionPool.from_url(
                        self.redis_url,
                        max_connections=self.max_connections,
                        socket_timeout=self.socket_timeout,
                        socket_connect_timeout=self.socket_timeout,
                        decode_responses=True,
                    )
                if self._client is None:
                    self._client = redis.Redis(connection_pool=self._pool)
                self._client.ping()
                self._redis_connected = True
                self._last_error = None
                return True
            except Exception as exc:
                self._redis_connected = False
                self._last_error = str(exc)
                return False

    def allow(self, client_key: str) -> RateLimitDecision:
        """Record a request for *client_key* if under quota and return decision."""
        key = (client_key or "anonymous").strip()
        now = time.time()

        if self.redis_url and (self._redis_connected or self._init_redis()):
            try:
                rkey = f"{self.namespace}:{key}"
                cutoff = now - self.window_seconds
                member = f"{now}:{uuid.uuid4().hex[:8]}"
                pipe = self._client.pipeline()
                pipe.zremrangebyscore(rkey, "-inf", cutoff)
                pipe.zcard(rkey)
                _, current_count = pipe.execute()
                if int(current_count) >= self.max_requests:
                    oldest = self._client.zrange(rkey, 0, 0, withscores=True)
                    reset_s = (
                        max(0.1, (float(oldest[0][1]) + self.window_seconds) - now)
                        if oldest
                        else self.window_seconds
                    )
                    return RateLimitDecision(
                        allowed=False,
                        limit=self.max_requests,
                        remaining=0,
                        reset_after_s=round(reset_s, 2),
                        backend="redis",
                    )
                pipe2 = self._client.pipeline()
                pipe2.zadd(rkey, {member: now})
                pipe2.pexpire(rkey, int(self.window_seconds * 1000) + 1000)
                pipe2.execute()
                remaining = max(0, self.max_requests - (int(current_count) + 1))
                return RateLimitDecision(
                    allowed=True,
                    limit=self.max_requests,
                    remaining=remaining,
                    reset_after_s=self.window_seconds,
                    backend="redis",
                )
            except Exception as exc:
                self._redis_connected = False
                self._last_error = str(exc)

        # In-memory sliding window fallback
        with self._lock:
            dq = self._buckets.setdefault(key, deque())
            cutoff = now - self.window_seconds
            while dq and dq[0] <= cutoff:
                dq.popleft()
            if len(dq) >= self.max_requests:
                reset_s = max(0.1, (dq[0] + self.window_seconds) - now) if dq else self.window_seconds
                return RateLimitDecision(
                    allowed=False,
                    limit=self.max_requests,
                    remaining=0,
                    reset_after_s=round(reset_s, 2),
                    backend="memory",
                )
            dq.append(now)
            remaining = max(0, self.max_requests - len(dq))
            return RateLimitDecision(
                allowed=True,
                limit=self.max_requests,
                remaining=remaining,
                reset_after_s=self.window_seconds,
                backend="memory",
            )

    def status(self) -> Dict[str, object]:
        return {
            "max_requests": self.max_requests,
            "window_seconds": self.window_seconds,
            "backend": "redis" if self._redis_connected else "memory",
            "redis_configured": bool(self.redis_url),
            "redis_connected": bool(self._redis_connected),
            "last_error": self._last_error,
        }

    def close(self) -> None:
        with self._lock:
            if self._client is not None:
                try:
                    self._client.close()
                except Exception:
                    pass
                self._client = None
            if self._pool is not None:
                try:
                    self._pool.disconnect()
                except Exception:
                    pass
                self._pool = None
            self._redis_connected = False


class RateLimitMiddleware(BaseHTTPMiddleware):
    """HTTP middleware enforcing `SlidingWindowRateLimiter` on API endpoints."""

    def __init__(
        self,
        app,
        limiter: SlidingWindowRateLimiter,
        enabled: bool = True,
        exempt_paths: Iterable[str] = ("/health/live", "/health/ready", "/health", "/docs", "/openapi.json"),
    ):
        super().__init__(app)
        self.limiter = limiter
        self.enabled = bool(enabled)
        self.exempt_paths = set(exempt_paths)

    @staticmethod
    def _client_identifier(request: Request) -> str:
        # Prefer distinct API key prefix over shared client IP when present
        api_key = request.headers.get("x-api-key") or request.headers.get("authorization", "")
        if api_key:
            return f"key:{hash(api_key) & 0xFFFFFFFF:08x}"
        xff = request.headers.get("x-forwarded-for", "")
        if xff:
            return f"ip:{xff.split(',')[0].strip()}"
        host = request.client.host if request.client else "local"
        return f"ip:{host}"

    async def dispatch(self, request: Request, call_next):
        if not self.enabled or request.url.path in self.exempt_paths:
            return await call_next(request)

        decision = self.limiter.allow(self._client_identifier(request))
        if not decision.allowed:
            return JSONResponse(
                status_code=429,
                content={
                    "error": "RATE_LIMIT_EXCEEDED",
                    "message": (
                        f"Rate limit exceeded ({decision.limit} requests per "
                        f"{int(self.limiter.window_seconds)}s). Retry after {decision.reset_after_s}s."
                    ),
                    "retry_after_seconds": decision.reset_after_s,
                },
                headers={
                    "Retry-After": str(max(1, int(decision.reset_after_s))),
                    "X-RateLimit-Limit": str(decision.limit),
                    "X-RateLimit-Remaining": "0",
                    "X-RateLimit-Backend": decision.backend,
                },
            )

        response = await call_next(request)
        response.headers["X-RateLimit-Limit"] = str(decision.limit)
        response.headers["X-RateLimit-Remaining"] = str(decision.remaining)
        response.headers["X-RateLimit-Backend"] = decision.backend
        return response
