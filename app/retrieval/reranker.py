"""
Cross-Encoder Reranker for Medical Hybrid RAG.

Scores (query, chunk) pairs jointly using a pretrained cross-encoder
(default: cross-encoder/ms-marco-MiniLM-L-6-v2) after initial RRF fusion
so the highest-precision evidence chunks are placed at the top of the prompt.
"""
from __future__ import annotations

import math
from typing import Any, Dict, List


def _sigmoid(x: float) -> float:
    if x >= 0:
        return 1.0 / (1.0 + math.exp(-min(x, 60.0)))
    exp_x = math.exp(max(x, -60.0))
    return exp_x / (1.0 + exp_x)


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

        pairs = [(query, doc.get("enriched_text") or doc.get("text", "")) for doc in documents]
        scores = self.model.predict(pairs)

        scored_docs: List[Dict[str, Any]] = []
        for doc, score in zip(documents, scores):
            logit = float(score)
            item = dict(doc)
            item["rerank_score"] = round(logit, 5)
            item["rerank_prob"] = round(_sigmoid(logit), 5)
            scored_docs.append(item)

        scored_docs.sort(key=lambda d: d["rerank_score"], reverse=True)
        reranked = scored_docs[:top_k]
        for rank_idx, doc in enumerate(reranked, 1):
            doc["rerank_rank"] = rank_idx
        return reranked
