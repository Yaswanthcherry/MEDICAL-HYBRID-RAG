"""
API Authentication, Request Size Cap, CORS & Security Headers Middleware (Day 20).

Features:
  - Env-gated API key auth (`API_AUTH_KEY` / `API_AUTH_KEYS` via `X-API-Key` or
    `Authorization: Bearer <token>`, or `API_AUTH_REQUIRED=true`) with constant-time compare
  - ASGI request body size limit (`MAX_REQUEST_BYTES`, default 1 MB -> HTTP `413`)
  - Security headers (`X-Content-Type-Options: nosniff`, `X-Frame-Options: DENY`,
    `Referrer-Policy: no-referrer`, `Cache-Control: no-store`)
  - CORS allowlist helper (`ALLOWED_ORIGINS`)
"""
from __future__ import annotations

import hmac
import os
import uuid
from typing import Iterable, List, Optional, Sequence, Set

from starlette.middleware.base import BaseHTTPMiddleware
from starlette.requests import Request
from starlette.responses import JSONResponse

from services.reliability import RAGTimeoutError


def parse_api_keys(explicit_keys: Optional[Sequence[str]] = None) -> List[str]:
    """Return configured API keys from explicit args or env (`API_AUTH_KEY` / `API_AUTH_KEYS`)."""
    keys: List[str] = []
    if explicit_keys is not None:
        for k in explicit_keys:
            cleaned = (k or "").strip()
            if cleaned and cleaned not in keys:
                keys.append(cleaned)
        return keys

    single = os.getenv("API_AUTH_KEY", "").strip()
    if single:
        keys.append(single)
    multi = os.getenv("API_AUTH_KEYS", "").strip()
    if multi:
        for part in multi.split(","):
            cleaned = part.strip()
            if cleaned and cleaned not in keys:
                keys.append(cleaned)
    return keys


def is_auth_enforced(
    keys: Sequence[str],
    require_auth: Optional[bool] = None,
) -> bool:
    """Enforce API key authentication whenever configured or explicitly required."""
    if require_auth is not None:
        return bool(require_auth)
    env_flag = os.getenv("API_AUTH_REQUIRED", "").strip().lower()
    if env_flag in ("1", "true", "yes", "on"):
        return True
    if env_flag in ("0", "false", "no", "off") and not keys:
        return False
    return len(keys) > 0


def get_allowed_origins(explicit_origins: Optional[Sequence[str]] = None) -> List[str]:
    """Parse CORS allowlist from `ALLOWED_ORIGINS` (defaults to local Streamlit UI)."""
    if explicit_origins is not None:
        return [o.strip() for o in explicit_origins if o and o.strip()]
    raw = os.getenv(
        "ALLOWED_ORIGINS",
        "http://localhost:8501,http://127.0.0.1:8501",
    ).strip()
    if not raw:
        return ["http://localhost:8501"]
    return [o.strip() for o in raw.split(",") if o.strip()]


def get_max_request_bytes(explicit_max_bytes: Optional[int] = None) -> int:
    if explicit_max_bytes is not None:
        return max(1024, int(explicit_max_bytes))
    raw = os.getenv("MAX_REQUEST_BYTES", "1048576").strip()
    try:
        return max(1024, int(raw))
    except ValueError:
        return 1_048_576


class APIAuthAndSecurityMiddleware(BaseHTTPMiddleware):
    """Enforces body-size limits, optional API key auth, and security response headers."""

    def __init__(
        self,
        app,
        api_keys: Optional[Sequence[str]] = None,
        require_auth: Optional[bool] = None,
        max_request_bytes: Optional[int] = None,
        exempt_paths: Iterable[str] = (
            "/health/live",
            "/health/ready",
            "/health",
            "/docs",
            "/openapi.json",
            "/redoc",
        ),
    ):
        super().__init__(app)
        self.api_keys = parse_api_keys(api_keys)
        self.enforce_auth = is_auth_enforced(self.api_keys, require_auth=require_auth)
        self.max_request_bytes = get_max_request_bytes(max_request_bytes)
        self.exempt_paths: Set[str] = set(exempt_paths)

    @staticmethod
    def _extract_presented_key(request: Request) -> Optional[str]:
        header_key = (request.headers.get("x-api-key") or "").strip()
        if header_key:
            return header_key
        auth = (request.headers.get("authorization") or "").strip()
        if auth.lower().startswith("bearer "):
            token = auth[7:].strip()
            if token:
                return token
        return None

    def _key_matches(self, presented: str) -> bool:
        return any(hmac.compare_digest(presented, valid) for valid in self.api_keys)

    @staticmethod
    def _apply_security_headers(response) -> None:
        response.headers.setdefault("X-Content-Type-Options", "nosniff")
        response.headers.setdefault("X-Frame-Options", "DENY")
        response.headers.setdefault("Referrer-Policy", "no-referrer")
        response.headers.setdefault("Cache-Control", "no-store")

    async def dispatch(self, request: Request, call_next):
        # 1. Enforce request body size cap before reading large payloads
        content_len = request.headers.get("content-length")
        if content_len:
            try:
                if int(content_len) > self.max_request_bytes:
                    resp = JSONResponse(
                        status_code=413,
                        content={
                            "error": "PAYLOAD_TOO_LARGE",
                            "message": f"Request payload exceeds MAX_REQUEST_BYTES ({self.max_request_bytes} bytes).",
                        },
                    )
                    self._apply_security_headers(resp)
                    return resp
            except ValueError:
                pass

        if request.method in ("POST", "PUT", "PATCH"):
            body = await request.body()
            if len(body) > self.max_request_bytes:
                resp = JSONResponse(
                    status_code=413,
                    content={
                        "error": "PAYLOAD_TOO_LARGE",
                        "message": f"Request payload exceeds MAX_REQUEST_BYTES ({self.max_request_bytes} bytes).",
                    },
                )
                self._apply_security_headers(resp)
                return resp

        # 2. API Key Auth Guard on protected routes (skip CORS preflight & health probes)
        if self.enforce_auth and request.method != "OPTIONS" and request.url.path not in self.exempt_paths:
            if not self.api_keys:
                resp = JSONResponse(
                    status_code=401,
                    content={
                        "error": "AUTH_MISCONFIGURED",
                        "message": "API authentication is required but no API_AUTH_KEY is configured.",
                    },
                )
                self._apply_security_headers(resp)
                return resp

            presented = self._extract_presented_key(request)
            if not presented:
                resp = JSONResponse(
                    status_code=401,
                    content={
                        "error": "UNAUTHORIZED",
                        "message": "Missing X-API-Key or Bearer authorization token.",
                    },
                )
                self._apply_security_headers(resp)
                return resp

            if not self._key_matches(presented):
                resp = JSONResponse(
                    status_code=403,
                    content={
                        "error": "FORBIDDEN",
                        "message": "Invalid API key.",
                    },
                )
                self._apply_security_headers(resp)
                return resp

        try:
            response = await call_next(request)
        except RAGTimeoutError:
            resp = JSONResponse(
                status_code=504,
                content={
                    "error": "GATEWAY_TIMEOUT",
                    "message": "Upstream retrieval or generation exceeded the request timeout.",
                    "request_id": f"req-{uuid.uuid4().hex[:10]}",
                },
            )
            self._apply_security_headers(resp)
            return resp
        except Exception:
            resp = JSONResponse(
                status_code=500,
                content={
                    "error": "INTERNAL_SERVER_ERROR",
                    "message": "An unexpected internal error occurred. Refer to request_id for diagnostics.",
                    "request_id": f"req-{uuid.uuid4().hex[:10]}",
                },
            )
            self._apply_security_headers(resp)
            return resp
        self._apply_security_headers(response)
        return response
