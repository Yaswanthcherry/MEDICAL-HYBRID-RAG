"""
Centralized Retrieval Configuration for Medical Hybrid RAG (Day 5).
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Dict, Literal, Optional

RetrievalMode = Literal[
    "dense",
    "bm25",
    "hybrid_weighted",
    "hybrid_rrf",
    "hybrid_rrf_rerank",
]

VALID_RETRIEVAL_MODES = (
    "dense",
    "bm25",
    "hybrid_weighted",
    "hybrid_rrf",
    "hybrid_rrf_rerank",
)

MODE_ALIASES = {
    "semantic": "dense",
    "sparse": "bm25",
    "keyword": "bm25",
    "hybrid": "hybrid_rrf",
}


def normalize_retrieval_mode(mode: Optional[str]) -> str:
    """Resolve mode aliases ('hybrid' -> 'hybrid_rrf', 'sparse' -> 'bm25') safely."""
    m = (mode or "hybrid_rrf").strip().lower()
    m = MODE_ALIASES.get(m, m)
    return m if m in VALID_RETRIEVAL_MODES else "hybrid_rrf"


@dataclass
class RetrievalConfig:
    """Typed configuration for tunable retrieval, fusion, reranking, and thresholding."""

    mode: RetrievalMode = "hybrid_rrf_rerank"
    dense_top_k: int = 10
    bm25_top_k: int = 10
    final_top_k: int = 5
    dense_weight: float = 0.5
    bm25_weight: float = 0.5
    rrf_k: int = 60
    min_relevance_threshold: Optional[float] = None
    rerank_enabled: bool = True
    rerank_top_k: int = 5
    rerank_strategy: str = "cross_encoder"
    rerank_batch_size: int = 16
    max_context_chars: Optional[int] = None
    context_score_dropoff: Optional[float] = None

    def __post_init__(self):
        self.mode = normalize_retrieval_mode(self.mode)  # type: ignore[assignment]
        self.dense_top_k = max(1, int(self.dense_top_k))
        self.bm25_top_k = max(1, int(self.bm25_top_k))
        self.final_top_k = max(1, int(self.final_top_k))
        self.rerank_top_k = max(1, int(self.rerank_top_k))
        self.rrf_k = max(1, int(self.rrf_k))
        self.dense_weight = float(self.dense_weight)
        self.bm25_weight = float(self.bm25_weight)
        self.rerank_strategy = (self.rerank_strategy or "cross_encoder").strip().lower()
        self.rerank_batch_size = max(1, int(self.rerank_batch_size))
        if self.min_relevance_threshold is not None:
            self.min_relevance_threshold = float(self.min_relevance_threshold)
        if self.max_context_chars is not None:
            self.max_context_chars = max(200, int(self.max_context_chars))
        if self.context_score_dropoff is not None:
            self.context_score_dropoff = max(0.0, min(1.0, float(self.context_score_dropoff)))

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "RetrievalConfig":
        valid_fields = {f for f in cls.__dataclass_fields__}
        filtered = {k: v for k, v in data.items() if k in valid_fields}
        return cls(**filtered)


RETRIEVAL_CONFIG: Dict[str, Any] = RetrievalConfig().to_dict()
