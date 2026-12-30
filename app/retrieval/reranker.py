"""
Cross-Encoder Reranker for Medical Hybrid RAG.

Scores (query, chunk) pairs jointly using a pretrained cross-encoder
(default: cross-encoder/ms-marco-MiniLM-L-6-v2) after initial RRF fusion
so the highest-precision evidence chunks are placed at the top of the prompt.
"""
from __future__ import annotations

import math
import re
from typing import Any, Dict, List, Optional

_TOKEN_RE = re.compile(r"[a-z0-9]+(?:[.-][a-z0-9]+)*", re.IGNORECASE)


def _sigmoid(x: float) -> float:
    if x >= 0:
        return 1.0 / (1.0 + math.exp(-min(x, 60.0)))
    exp_x = math.exp(max(x, -60.0))
    return exp_x / (1.0 + exp_x)


class CrossEncoderReranker:
    """Reranks candidate document chunks against a query via CrossEncoder."""

    DEFAULT_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"

    def __init__(
        self,
        model_name: str = DEFAULT_MODEL,
        model: Any = None,
        batch_size: int = 16,
    ):
        self.model_name = model_name
        self._model = model
        self.batch_size = max(1, int(batch_size))

    @property
    def model(self):
        if self._model is None:
            from sentence_transformers import CrossEncoder
            self._model = CrossEncoder(self.model_name)
        return self._model

    def rerank(
        self,
        query: str,
        documents: List[Dict[str, Any]],
        top_k: int = 5,
        batch_size: Optional[int] = None,
    ) -> List[Dict[str, Any]]:
        """Score and re-order *documents* by batched cross-encoder relevance to *query*."""
        if not documents:
            return []

        bsz = max(1, int(batch_size if batch_size is not None else self.batch_size))
        pairs = [(query, doc.get("enriched_text") or doc.get("text", "")) for doc in documents]
        scores: List[float] = []
        for i in range(0, len(pairs), bsz):
            batch_scores = self.model.predict(pairs[i : i + bsz])
            scores.extend(float(s) for s in batch_scores)

        scored_docs: List[Dict[str, Any]] = []
        for doc, logit in zip(documents, scores):
            item = dict(doc)
            item["rerank_score"] = round(logit, 5)
            item["rerank_prob"] = round(_sigmoid(logit), 5)
            item["rerank_strategy"] = "cross_encoder"
            scored_docs.append(item)

        scored_docs.sort(key=lambda d: d["rerank_score"], reverse=True)
        reranked = scored_docs[:top_k]
        for rank_idx, doc in enumerate(reranked, 1):
            doc["rerank_rank"] = rank_idx
        return reranked


class MetadataAwareReranker:
    """Fast zero-download reranker fusing lexical overlap, patient ID match, and RRF rank."""

    _STOPWORDS = frozenset({
        "what", "was", "were", "is", "are", "the", "a", "an", "and", "or",
        "of", "in", "on", "to", "for", "with", "did", "does", "show", "check",
        "patient", "report", "results", "result", "level", "values", "value",
    })

    def __init__(self, patient_boost: float = 2.0, section_boost: float = 0.75):
        self.patient_boost = float(patient_boost)
        self.section_boost = float(section_boost)

    def rerank(
        self,
        query: str,
        documents: List[Dict[str, Any]],
        top_k: int = 5,
        batch_size: Optional[int] = None,
    ) -> List[Dict[str, Any]]:
        if not documents:
            return []

        raw_q_toks = set(_TOKEN_RE.findall((query or "").lower()))
        q_toks = {t for t in raw_q_toks if t not in self._STOPWORDS and len(t) > 1} or raw_q_toks
        q_pids = {t.upper() for t in raw_q_toks if t.startswith("syn-")}

        scored_docs: List[Dict[str, Any]] = []
        for doc in documents:
            text = str(doc.get("enriched_text") or doc.get("original_text") or doc.get("text") or "")
            d_toks = set(_TOKEN_RE.findall(text.lower()))
            overlap = (len(q_toks & d_toks) / max(1, len(q_toks))) if q_toks else 0.0

            doc_id = str(doc.get("report_id") or doc.get("document_id") or "").strip().upper()
            id_term = 0.0
            if q_pids:
                id_term = self.patient_boost if doc_id in q_pids else -self.patient_boost

            sec = str(doc.get("section") or "").lower()
            sec_toks = {t for t in _TOKEN_RE.findall(sec) if t not in self._STOPWORDS}
            sec_term = self.section_boost * (len(q_toks & sec_toks) / max(1, len(sec_toks))) if sec_toks else 0.0

            base_rrf = float(doc.get("rrf_norm_score") or doc.get("dense_score") or doc.get("bm25_norm_score") or 0.0)
            logit = -1.0 + (4.2 * overlap) + id_term + sec_term + (2.0 * base_rrf)

            item = dict(doc)
            item["rerank_score"] = round(logit, 5)
            item["rerank_prob"] = round(_sigmoid(logit), 5)
            item["rerank_strategy"] = "metadata_aware"
            scored_docs.append(item)

        scored_docs.sort(key=lambda d: d["rerank_score"], reverse=True)
        reranked = scored_docs[:top_k]
        for rank_idx, doc in enumerate(reranked, 1):
            doc["rerank_rank"] = rank_idx
        return reranked
