"""
Optional HTTP Client Bridge for Split Streamlit -> FastAPI Deployment (Day 23).

When `RAG_API_URL` is configured (e.g., `http://api:8000` in Docker Compose or a
cloud FastAPI URL on Render/Railway/Fly.io), Streamlit forwards health checks,
queries, HITL resume calls, and ingestion jobs over HTTP without loading a second
in-process FAISS/CrossEncoder stack.
"""
from __future__ import annotations

import os
from typing import Any, Dict, List, Optional

import httpx


def is_production_env() -> bool:
    return os.getenv("APP_ENV", "development").strip().lower() in ("prod", "production")


def get_remote_api_config() -> Dict[str, Any]:
    url = os.getenv("RAG_API_URL", "").strip().rstrip("/")
    api_key = os.getenv("RAG_API_KEY", "").strip() or os.getenv("API_AUTH_KEY", "").strip()
    return {
        "enabled": bool(url),
        "api_url": url,
        "has_api_key": bool(api_key),
    }


class RemoteRAGClient:
    """Thin synchronous `httpx` bridge to FastAPI `/health/ready`, `/query`, `/review`, `/ingest`."""

    def __init__(
        self,
        base_url: Optional[str] = None,
        api_key: Optional[str] = None,
        timeout_s: float = 45.0,
        transport: Optional[httpx.BaseTransport] = None,
    ):
        raw_url = base_url if base_url is not None else os.getenv("RAG_API_URL", "")
        self.base_url = raw_url.strip().rstrip("/")
        raw_key = (
            api_key
            if api_key is not None
            else (os.getenv("RAG_API_KEY", "") or os.getenv("API_AUTH_KEY", ""))
        )
        self.api_key = raw_key.strip()
        self.timeout_s = max(2.0, float(timeout_s))
        self._transport = transport

    def _headers(self) -> Dict[str, str]:
        hdrs = {"Content-Type": "application/json"}
        if self.api_key:
            hdrs["X-API-Key"] = self.api_key
        return hdrs

    def _client(self) -> httpx.Client:
        kwargs: Dict[str, Any] = {
            "base_url": self.base_url or "http://127.0.0.1:8000",
            "timeout": httpx.Timeout(self.timeout_s),
        }
        if self._transport is not None:
            kwargs["transport"] = self._transport
        return httpx.Client(**kwargs)

    def check_ready(self) -> Dict[str, Any]:
        with self._client() as client:
            resp = client.get("/health/ready", headers=self._headers())
            data = resp.json() if resp.content else {}
            if resp.status_code == 200:
                return {"ok": True, "status_code": 200, "data": data}
            return {"ok": False, "status_code": resp.status_code, "data": data}

    def query(
        self,
        *,
        query: str,
        mode: Optional[str] = None,
        top_k: Optional[int] = None,
        use_rewriter: bool = False,
        use_multi_query: bool = False,
        use_reranker: Optional[bool] = None,
        use_hyde: bool = False,
        use_cache: bool = True,
        multi_agent_rag: bool = False,
        parallel_graph: bool = True,
        thread_id: str = "default",
        authorized_patient_ids: Optional[List[str]] = None,
        require_human_review: bool = False,
    ) -> Dict[str, Any]:
        payload = {
            "query": query,
            "mode": mode,
            "top_k": top_k,
            "use_rewriter": use_rewriter,
            "use_multi_query": use_multi_query,
            "use_reranker": use_reranker,
            "use_hyde": use_hyde,
            "use_cache": use_cache,
            "multi_agent_rag": multi_agent_rag,
            "parallel_graph": parallel_graph,
            "thread_id": thread_id,
            "authorized_patient_ids": authorized_patient_ids,
            "require_human_review": require_human_review,
        }
        with self._client() as client:
            resp = client.post("/query", json=payload, headers=self._headers())
            resp.raise_for_status()
            return resp.json()

    def resume_review(
        self,
        *,
        thread_id: str,
        decision: str,
        reviewer: str = "Clinician",
        notes: str = "",
    ) -> Dict[str, Any]:
        with self._client() as client:
            resp = client.post(
                "/review",
                json={
                    "thread_id": thread_id,
                    "decision": decision,
                    "reviewer": reviewer,
                    "notes": notes,
                },
                headers=self._headers(),
            )
            resp.raise_for_status()
            return resp.json()

    def ingest_paths(
        self,
        *,
        paths: List[str],
        chunking_strategy: str = "contextual",
        reset_index: bool = False,
        batch_size: int = 32,
    ) -> Dict[str, Any]:
        with self._client() as client:
            resp = client.post(
                "/ingest",
                json={
                    "paths": paths,
                    "chunking_strategy": chunking_strategy,
                    "reset_index": reset_index,
                    "batch_size": batch_size,
                },
                headers=self._headers(),
            )
            resp.raise_for_status()
            return resp.json()
