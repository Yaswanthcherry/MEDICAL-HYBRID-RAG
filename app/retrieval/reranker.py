"""
Cross-Encoder Reranker for Medical Hybrid RAG.

Scores (query, chunk) pairs jointly using a pretrained cross-encoder
(default: cross-encoder/ms-marco-MiniLM-L-6-v2) after initial RRF fusion
so the highest-precision evidence chunks are placed at the top of the prompt.
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional


class CrossEncoderReranker:
    """Reranks candidate document chunks against a query via CrossEncoder."""

    DEFAULT_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"

    def __init__(self, model_name: str = DEFAULT_MODEL, model: Any = None):
        self.model_name = model_name
        self._model = model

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
    ) -> List[Dict[str, Any]]:
        """Score and re-order *documents* by cross-encoder relevance to *query*."""
        if not documents:
            return []

        pairs = [(query, doc.get("original_text") or doc.get("text", "")) for doc in documents]
        scores = self.model.predict(pairs)

        scored_docs: List[Dict[str, Any]] = []
        for doc, score in zip(documents, scores):
            item = dict(doc)
            item["rerank_score"] = round(float(score), 5)
            scored_docs.append(item)

        scored_docs.sort(key=lambda d: d["rerank_score"], reverse=True)
        reranked = scored_docs[:top_k]
        for rank_idx, doc in enumerate(reranked, 1):
            doc["rerank_rank"] = rank_idx
        return reranked
