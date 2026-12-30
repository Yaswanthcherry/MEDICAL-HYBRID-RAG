"""
Document-Aware Semantic & Exact-Match Cache for Medical Hybrid RAG (Day 7).

Features:
  - Query embedding via existing SentenceTransformer (`all-MiniLM-L6-v2`)
  - Cosine similarity matching (default threshold = 0.90) + ExactMatchCache mode
  - Patient/Record Entity Isolation Guardrail: queries referencing different
    patient/record IDs (e.g. SYN-001 vs SYN-002) or names NEVER collide even
    when semantic similarity exceeds threshold
  - Deterministic `corpus_fingerprint` namespacing so re-indexing, switching
    chunking strategies, or changing retrieval config invalidates stale entries
  - TTL expiration, max-size LRU eviction, and thread-safe hit/miss tracking
"""
from __future__ import annotations

import hashlib
import json
import re
import threading
import time
from collections import OrderedDict
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

_RECORD_ID_RE = re.compile(r"\bSYN-\d{3}\b", flags=re.IGNORECASE)
_PATIENT_NAME_TOKENS = (
    "aarav",
    "mehta",
    "nila",
    "raman",
    "dev",
    "iyer",
)


def extract_query_entities(query: str) -> Tuple[str, ...]:
    """Extract normalized patient/record identifiers from *query* so distinct
    patients never share a semantic cache hit.
    """
    q_lower = (query or "").lower()
    entities = set()
    for match in _RECORD_ID_RE.findall(q_lower):
        entities.add(match.upper())
    for name in _PATIENT_NAME_TOKENS:
        if re.search(rf"\b{name}\b", q_lower):
            entities.add(f"NAME:{name}")
    return tuple(sorted(entities))


def normalize_acl_scope(authorized_patient_ids: Optional[Sequence[str]] = None) -> str:
    """Normalize caller ACL scope into a deterministic string key."""
    if authorized_patient_ids is None:
        return "*"
    cleaned = sorted({
        str(p).strip().upper()
        for p in authorized_patient_ids
        if isinstance(p, str) and str(p).strip()
    })
    return ",".join(cleaned) if cleaned else "__EMPTY__"


def compute_corpus_fingerprint(
    documents: List[Dict[str, Any]],
    chunking_strategy: str = "fixed",
    retrieval_config: Optional[Dict[str, Any]] = None,
    authorized_patient_ids: Optional[Sequence[str]] = None,
) -> str:
    """Compute a deterministic SHA-256 fingerprint over indexed chunks, chunking
    strategy, retrieval configuration, and caller ACL scope.
    """
    doc_markers = sorted(
        f"{d.get('chunk_id', '')}|{d.get('document_id', '')}|{len(d.get('text', ''))}"
        for d in (documents or [])
    )
    payload = {
        "count": len(documents or []),
        "docs_digest": hashlib.sha256("\n".join(doc_markers).encode("utf-8")).hexdigest(),
        "chunking_strategy": (chunking_strategy or "fixed").lower(),
        "retrieval_config": retrieval_config or {},
        "acl_scope": normalize_acl_scope(authorized_patient_ids),
    }
    raw = json.dumps(payload, sort_keys=True, default=str)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:24]


@dataclass
class _CacheEntry:
    key: str
    query: str
    normalized_query: str
    embedding: Optional[np.ndarray]
    entities: Tuple[str, ...]
    corpus_fingerprint: str
    answer: str
    sources: List[Dict[str, Any]]
    trace: Dict[str, Any]
    created_at: float
    acl_scope: str = "*"


class SemanticCache:
    """Thread-safe LRU + TTL semantic cache with entity and corpus isolation."""

    def __init__(
        self,
        embed_fn: Optional[Callable[[List[str]], np.ndarray]] = None,
        model_name: str = "all-MiniLM-L6-v2",
        similarity_threshold: float = 0.90,
        ttl_seconds: Optional[float] = 3600.0,
        max_size: int = 256,
        exact_match_only: bool = False,
    ):
        self._embed_fn = embed_fn
        self.model_name = model_name
        self._model = None
        self.similarity_threshold = float(similarity_threshold)
        self.ttl_seconds = ttl_seconds
        self.max_size = max(1, int(max_size))
        self.exact_match_only = bool(exact_match_only)

        self._lock = threading.Lock()
        self._entries: "OrderedDict[str, _CacheEntry]" = OrderedDict()
        self.cache_hits = 0
        self.cache_misses = 0

    def _embed_query(self, query: str) -> np.ndarray:
        if self._embed_fn is not None:
            vec = np.asarray(self._embed_fn([query]), dtype="float32")[0]
        else:
            if self._model is None:
                from sentence_transformers import SentenceTransformer
                self._model = SentenceTransformer(self.model_name)
            vec = np.asarray(
                self._model.encode([query], convert_to_numpy=True, show_progress_bar=False)[0],
                dtype="float32",
            )
        norm = float(np.linalg.norm(vec))
        return vec / norm if norm > 0 else vec

    @staticmethod
    def _normalize_query(query: str) -> str:
        return re.sub(r"\s+", " ", (query or "").strip().lower())

    def _is_expired(self, entry: _CacheEntry, now: float) -> bool:
        return self.ttl_seconds is not None and (now - entry.created_at) > self.ttl_seconds

    def _evict_expired(self, now: float):
        expired_keys = [k for k, v in self._entries.items() if self._is_expired(v, now)]
        for k in expired_keys:
            self._entries.pop(k, None)

    def get(
        self,
        query: str,
        corpus_fingerprint: str = "",
        authorized_patient_ids: Optional[Sequence[str]] = None,
    ) -> Optional[Dict[str, Any]]:
        """Look up *query* within *corpus_fingerprint* and *authorized_patient_ids* ACL scope."""
        norm_q = self._normalize_query(query)
        if not norm_q:
            with self._lock:
                self.cache_misses += 1
            return None

        entities = extract_query_entities(query)
        acl_scope = normalize_acl_scope(authorized_patient_ids)
        q_vec = None if self.exact_match_only else self._embed_query(query)
        now = time.time()

        with self._lock:
            self._evict_expired(now)

            # Fast path: exact match inside same corpus fingerprint & ACL scope
            exact_key = f"{corpus_fingerprint}::{acl_scope}::{norm_q}"
            if exact_key in self._entries:
                entry = self._entries[exact_key]
                self._entries.move_to_end(exact_key)
                self.cache_hits += 1
                return {
                    "answer": entry.answer,
                    "sources": [dict(s) for s in entry.sources],
                    "trace": dict(entry.trace),
                    "cache_similarity": 1.0,
                    "cache_type": "exact",
                    "matched_query": entry.query,
                }

            if self.exact_match_only:
                self.cache_misses += 1
                return None

            # Semantic similarity scan restricted to matching corpus_fingerprint, ACL scope & entities
            best_key: Optional[str] = None
            best_sim = -1.0
            for key, entry in self._entries.items():
                if entry.corpus_fingerprint != corpus_fingerprint:
                    continue
                if entry.acl_scope != acl_scope:
                    continue
                if entry.entities != entities:
                    continue
                if entry.embedding is None or q_vec is None:
                    continue
                sim = float(np.dot(q_vec, entry.embedding))
                if sim >= self.similarity_threshold and sim > best_sim:
                    best_sim = sim
                    best_key = key

            if best_key is not None:
                entry = self._entries[best_key]
                self._entries.move_to_end(best_key)
                self.cache_hits += 1
                return {
                    "answer": entry.answer,
                    "sources": [dict(s) for s in entry.sources],
                    "trace": dict(entry.trace),
                    "cache_similarity": round(best_sim, 5),
                    "cache_type": "semantic",
                    "matched_query": entry.query,
                }

            self.cache_misses += 1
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
        """Insert or update a cached response under *corpus_fingerprint* and ACL scope."""
        norm_q = self._normalize_query(query)
        if not norm_q or not answer:
            return

        entities = extract_query_entities(query)
        acl_scope = normalize_acl_scope(authorized_patient_ids)
        q_vec = None if self.exact_match_only else self._embed_query(query)
        key = f"{corpus_fingerprint}::{acl_scope}::{norm_q}"

        with self._lock:
            self._entries[key] = _CacheEntry(
                key=key,
                query=query,
                normalized_query=norm_q,
                embedding=q_vec,
                entities=entities,
                corpus_fingerprint=corpus_fingerprint,
                answer=answer,
                sources=[dict(s) for s in (sources or [])],
                trace=dict(trace or {}),
                created_at=time.time(),
                acl_scope=acl_scope,
            )
            self._entries.move_to_end(key)
            while len(self._entries) > self.max_size:
                self._entries.popitem(last=False)

    def invalidate_corpus(self, corpus_fingerprint: Optional[str] = None):
        """Drop entries matching *corpus_fingerprint*, or clear all if None."""
        with self._lock:
            if corpus_fingerprint is None:
                self._entries.clear()
            else:
                stale = [
                    k for k, v in self._entries.items() if v.corpus_fingerprint == corpus_fingerprint
                ]
                for k in stale:
                    self._entries.pop(k, None)

    def clear(self):
        with self._lock:
            self._entries.clear()
            self.cache_hits = 0
            self.cache_misses = 0

    @property
    def hit_rate(self) -> float:
        with self._lock:
            total = self.cache_hits + self.cache_misses
            return round(self.cache_hits / total, 4) if total > 0 else 0.0

    def stats(self) -> Dict[str, Any]:
        with self._lock:
            total = self.cache_hits + self.cache_misses
            return {
                "mode": "exact" if self.exact_match_only else "semantic",
                "similarity_threshold": self.similarity_threshold,
                "size": len(self._entries),
                "max_size": self.max_size,
                "cache_hits": self.cache_hits,
                "cache_misses": self.cache_misses,
                "hit_rate": round(self.cache_hits / total, 4) if total > 0 else 0.0,
            }


class ExactMatchCache(SemanticCache):
    """Exact-match normalized query cache (benchmark baseline)."""

    def __init__(
        self,
        ttl_seconds: Optional[float] = 3600.0,
        max_size: int = 256,
    ):
        super().__init__(
            embed_fn=None,
            similarity_threshold=1.0,
            ttl_seconds=ttl_seconds,
            max_size=max_size,
            exact_match_only=True,
        )
