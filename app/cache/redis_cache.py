"""
Redis-Backed Distributed Semantic Cache with In-Memory Fallback (Day 20).

Preserves Day 7 guarantees:
  - Deterministic `corpus_fingerprint` namespacing (re-indexing invalidates stale entries)
  - Strict patient/record entity isolation (`extract_query_entities`)
  - Seamless fallback to in-memory `SemanticCache` whenever `REDIS_URL` is unset,
    `redis` is unavailable, or a Redis server cannot be reached
"""
from __future__ import annotations

import json
import os
import threading
import time
from typing import Any, Callable, Dict, List, Optional, Sequence

import numpy as np

from .semantic_cache import SemanticCache, extract_query_entities, normalize_acl_scope


class RedisSemanticCache(SemanticCache):
    """SemanticCache with optional Redis distributed storage + connection pooling."""

    def __init__(
        self,
        embed_fn: Optional[Callable[[List[str]], np.ndarray]] = None,
        redis_url: Optional[str] = None,
        model_name: str = "all-MiniLM-L6-v2",
        similarity_threshold: float = 0.90,
        ttl_seconds: Optional[float] = 3600.0,
        max_size: int = 256,
        exact_match_only: bool = False,
        namespace: str = "medical_rag:cache",
        max_connections: int = 20,
        socket_timeout: float = 1.0,
    ):
        super().__init__(
            embed_fn=embed_fn,
            model_name=model_name,
            similarity_threshold=similarity_threshold,
            ttl_seconds=ttl_seconds,
            max_size=max_size,
            exact_match_only=exact_match_only,
        )
        self.redis_url = (
            redis_url if redis_url is not None else os.getenv("REDIS_URL", "")
        ).strip()
        self.namespace = namespace
        self.max_connections = max(2, int(max_connections))
        self.socket_timeout = max(0.2, float(socket_timeout))
        self._redis_lock = threading.RLock()
        self._pool = None
        self._client = None
        self._redis_connected = False
        self._last_redis_error: Optional[str] = None

        if self.redis_url:
            self._init_redis()

    def _init_redis(self) -> bool:
        with self._redis_lock:
            if not self.redis_url:
                return False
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
                self._last_redis_error = None
                return True
            except Exception as exc:
                self._redis_connected = False
                self._last_redis_error = str(exc)
                return False

    def _redis_index_key(self, corpus_fingerprint: str) -> str:
        return f"{self.namespace}:idx:{corpus_fingerprint}"

    def _redis_entry_key(self, corpus_fingerprint: str, acl_scope: str, norm_q: str) -> str:
        return f"{self.namespace}:entry:{corpus_fingerprint}::{acl_scope}::{norm_q}"

    def ping(self) -> Dict[str, Any]:
        """Probe Redis connectivity without raising."""
        if not self.redis_url:
            return {
                "configured": False,
                "connected": False,
                "backend": "memory_fallback",
                "error": None,
            }
        ok = self._init_redis()
        return {
            "configured": True,
            "connected": ok,
            "backend": "redis" if ok else "memory_fallback",
            "error": None if ok else self._last_redis_error,
        }

    def get(
        self,
        query: str,
        corpus_fingerprint: str = "",
        authorized_patient_ids: Optional[Sequence[str]] = None,
    ) -> Optional[Dict[str, Any]]:
        # Check fast in-process SemanticCache first
        local_hit = super().get(
            query,
            corpus_fingerprint=corpus_fingerprint,
            authorized_patient_ids=authorized_patient_ids,
        )
        if local_hit is not None:
            local_hit.setdefault("cache_backend", "redis" if self._redis_connected else "memory")
            return local_hit

        if not self.redis_url:
            return None
        if not self._redis_connected and not self._init_redis():
            return None

        norm_q = self._normalize_query(query)
        query_entities = extract_query_entities(query)
        acl_scope = normalize_acl_scope(authorized_patient_ids)
        try:
            idx_key = self._redis_index_key(corpus_fingerprint)
            # 1) Exact normalized match lookup in Redis
            exact_key = self._redis_entry_key(corpus_fingerprint, acl_scope, norm_q)
            raw_exact = self._client.get(exact_key)
            if raw_exact:
                payload = json.loads(raw_exact)
                if (
                    tuple(payload.get("entities", [])) == query_entities
                    and payload.get("acl_scope", "*") == acl_scope
                ):
                    with self._lock:
                        # Compensate for the miss incremented by super().get() above
                        self.cache_misses = max(0, self.cache_misses - 1)
                        self.cache_hits += 1
                    return {
                        "answer": payload["answer"],
                        "sources": payload.get("sources", []),
                        "trace": payload.get("trace", {}),
                        "cache_hit": True,
                        "cache_similarity": 1.0,
                        "cache_type": "exact",
                        "cache_backend": "redis",
                        "matched_query": payload.get("query", query),
                    }

            if self.exact_match_only:
                return None

            # 2) Semantic scan bounded by corpus_fingerprint index in Redis
            entry_keys = list(self._client.smembers(idx_key) or [])
            if not entry_keys:
                return None
            q_vec = self._embed_query(query)
            best_sim = -1.0
            best_payload: Optional[Dict[str, Any]] = None
            raw_values = self._client.mget(entry_keys[: self.max_size])
            for ek, raw_val in zip(entry_keys, raw_values):
                if not raw_val:
                    self._client.srem(idx_key, ek)
                    continue
                payload = json.loads(raw_val)
                if (
                    tuple(payload.get("entities", [])) != query_entities
                    or payload.get("acl_scope", "*") != acl_scope
                ):
                    continue
                vec_list = payload.get("embedding")
                if not vec_list:
                    continue
                e_vec = np.asarray(vec_list, dtype=np.float32)
                sim = float(np.dot(q_vec, e_vec))
                if sim > best_sim:
                    best_sim = sim
                    best_payload = payload

            if best_payload is not None and best_sim >= self.similarity_threshold:
                with self._lock:
                    self.cache_misses = max(0, self.cache_misses - 1)
                    self.cache_hits += 1
                return {
                    "answer": best_payload["answer"],
                    "sources": best_payload.get("sources", []),
                    "trace": best_payload.get("trace", {}),
                    "cache_hit": True,
                    "cache_similarity": round(best_sim, 5),
                    "cache_type": "semantic",
                    "cache_backend": "redis",
                    "matched_query": best_payload.get("query", query),
                }
        except Exception as exc:
            self._redis_connected = False
            self._last_redis_error = str(exc)
        return None

    def set(
        self,
        query: str,
        answer: str,
        sources: Optional[List[Dict[str, Any]]] = None,
        trace: Optional[Dict[str, Any]] = None,
        corpus_fingerprint: str = "",
        authorized_patient_ids: Optional[Sequence[str]] = None,
    ):
        super().set(
            query=query,
            answer=answer,
            sources=sources,
            trace=trace,
            corpus_fingerprint=corpus_fingerprint,
            authorized_patient_ids=authorized_patient_ids,
        )
        if not self.redis_url:
            return
        if not self._redis_connected and not self._init_redis():
            return

        norm_q = self._normalize_query(query)
        if not norm_q or not answer:
            return
        entities = extract_query_entities(query)
        acl_scope = normalize_acl_scope(authorized_patient_ids)
        q_vec = None if self.exact_match_only else self._embed_query(query)
        entry_key = self._redis_entry_key(corpus_fingerprint, acl_scope, norm_q)
        idx_key = self._redis_index_key(corpus_fingerprint)

        payload = {
            "query": query,
            "normalized_query": norm_q,
            "embedding": q_vec.tolist() if q_vec is not None else None,
            "entities": list(entities),
            "acl_scope": acl_scope,
            "corpus_fingerprint": corpus_fingerprint,
            "answer": answer,
            "sources": [dict(s) for s in (sources or [])],
            "trace": dict(trace or {}),
            "created_at": time.time(),
        }
        try:
            serialized = json.dumps(payload, default=str)
            pipe = self._client.pipeline()
            if self.ttl_seconds and self.ttl_seconds > 0:
                pipe.setex(entry_key, max(1, int(self.ttl_seconds)), serialized)
                pipe.sadd(idx_key, entry_key)
                pipe.expire(idx_key, max(1, int(self.ttl_seconds)))
            else:
                pipe.set(entry_key, serialized)
                pipe.sadd(idx_key, entry_key)
            pipe.execute()
        except Exception as exc:
            self._redis_connected = False
            self._last_redis_error = str(exc)

    def invalidate_corpus(self, corpus_fingerprint: Optional[str] = None):
        super().invalidate_corpus(corpus_fingerprint=corpus_fingerprint)
        if not self.redis_url or not self._redis_connected:
            return
        try:
            if corpus_fingerprint is not None:
                idx_key = self._redis_index_key(corpus_fingerprint)
                keys = list(self._client.smembers(idx_key) or [])
                if keys:
                    self._client.delete(*keys)
                self._client.delete(idx_key)
        except Exception as exc:
            self._redis_connected = False
            self._last_redis_error = str(exc)

    def stats(self) -> Dict[str, Any]:
        base = super().stats()
        base.update(
            {
                "backend": "redis" if self._redis_connected else "memory_fallback",
                "redis_configured": bool(self.redis_url),
                "redis_connected": bool(self._redis_connected),
                "redis_last_error": self._last_redis_error,
            }
        )
        return base

    def close(self) -> None:
        """Close pooled Redis client connections cleanly during shutdown."""
        with self._redis_lock:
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
