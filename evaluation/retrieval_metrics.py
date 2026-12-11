"""
Deterministic Retrieval Metrics & Configuration Comparison (Day 6).

Computes Recall@K, Precision@K, MRR, nDCG@K, Context Precision, and Context Recall
against ground-truth evidence markers so retrieval quality can be evaluated
independently from LLM generation quality.
"""
from __future__ import annotations

import math
import time
from typing import Any, Dict, List, Optional

from retrieval.retrieval_config import RetrievalConfig


def _doc_text(doc: Dict[str, Any]) -> str:
    return (doc.get("original_text") or doc.get("text", "")).lower()


def graded_relevance(doc: Dict[str, Any], item: Dict[str, Any]) -> int:
    """Assign graded relevance (0, 1, or 2) based on record alignment and keywords."""
    txt = _doc_text(doc)
    keywords = [k.lower() for k in item.get("relevant_chunk_keywords", [])]
    if not keywords:
        return 0

    target = (item.get("target_record") or "").upper()
    doc_id = (doc.get("document_id") or "").upper()
    record_match = (
        target in ("", "MULTI")
        or doc_id == target
        or target.lower() in txt
    )

    hits = sum(1 for kw in keywords if kw in txt)
    if hits == 0:
        return 0
    if record_match and hits == len(keywords):
        return 2
    if record_match or hits >= max(1, len(keywords) // 2):
        return 1
    return 0


def compute_retrieval_metrics(
    retrieved_docs: List[Dict[str, Any]],
    all_corpus_docs: List[Dict[str, Any]],
    item: Dict[str, Any],
    k: int = 5,
) -> Dict[str, float]:
    """Compute Recall@K, Precision@K, MRR, nDCG@K, Context Precision, and Context Recall."""
    keywords = [kw.lower() for kw in item.get("relevant_chunk_keywords", [])]
    combined = " ".join(_doc_text(d) for d in retrieved_docs)

    # Context Recall / Recall@K: fraction of ground-truth evidence markers covered
    recall_k = (
        sum(1 for kw in keywords if kw in combined) / len(keywords)
        if keywords
        else 1.0
    )

    gains = [graded_relevance(d, item) for d in retrieved_docs]
    rel_count = sum(1 for g in gains if g > 0)
    precision_k = rel_count / len(retrieved_docs) if retrieved_docs else 0.0

    # Context Precision: weighted average precision at each relevant rank (RAGAS-style AP)
    if rel_count > 0:
        precisions_at_rel = []
        running_rel = 0
        for rank_idx, g in enumerate(gains, 1):
            if g > 0:
                running_rel += 1
                precisions_at_rel.append(running_rel / rank_idx)
        context_precision = sum(precisions_at_rel) / len(precisions_at_rel)
    else:
        context_precision = 0.0

    # MRR: reciprocal rank of first fully relevant chunk (fallback 0.5/rank for partial)
    mrr = 0.0
    for rank_idx, g in enumerate(gains, 1):
        if g == 2:
            mrr = 1.0 / rank_idx
            break
    if mrr == 0.0:
        for rank_idx, g in enumerate(gains, 1):
            if g == 1:
                mrr = 0.5 / rank_idx
                break

    # nDCG@K
    dcg = sum((2 ** g - 1) / math.log2(i + 2) for i, g in enumerate(gains))
    ideal_gains = sorted(
        [graded_relevance(d, item) for d in all_corpus_docs], reverse=True
    )[: max(k, len(retrieved_docs), 1)]
    idcg = sum((2 ** g - 1) / math.log2(i + 2) for i, g in enumerate(ideal_gains))
    ndcg_k = (dcg / idcg) if idcg > 0 else 0.0

    return {
        "recall_at_k": round(recall_k, 4),
        "precision_at_k": round(precision_k, 4),
        "mrr": round(mrr, 4),
        "ndcg_at_k": round(ndcg_k, 4),
        "context_precision": round(context_precision, 4),
        "context_recall": round(recall_k, 4),
        "relevant_chunks_found": rel_count,
    }


DEFAULT_RETRIEVAL_COMPARISON_CONFIGS: List[Dict[str, Any]] = [
    {
        "name": "Dense",
        "config": RetrievalConfig(
            mode="dense",
            dense_top_k=10,
            final_top_k=5,
            rerank_enabled=False,
        ),
    },
    {
        "name": "BM25",
        "config": RetrievalConfig(
            mode="bm25",
            bm25_top_k=10,
            final_top_k=5,
            rerank_enabled=False,
        ),
    },
    {
        "name": "Hybrid (Weighted)",
        "config": RetrievalConfig(
            mode="hybrid_weighted",
            dense_top_k=10,
            bm25_top_k=10,
            final_top_k=5,
            dense_weight=0.5,
            bm25_weight=0.5,
            rerank_enabled=False,
        ),
    },
    {
        "name": "Hybrid + RRF",
        "config": RetrievalConfig(
            mode="hybrid_rrf",
            dense_top_k=10,
            bm25_top_k=10,
            final_top_k=5,
            rrf_k=60,
            rerank_enabled=False,
        ),
    },
    {
        "name": "Hybrid + RRF + Reranker",
        "config": RetrievalConfig(
            mode="hybrid_rrf_rerank",
            dense_top_k=15,
            bm25_top_k=15,
            final_top_k=5,
            rerank_top_k=5,
            rrf_k=60,
            rerank_enabled=True,
        ),
    },
]


def compare_retrieval_configs(
    pipeline,
    dataset: List[Dict[str, Any]],
    configs: Optional[List[Dict[str, Any]]] = None,
    chunking_strategy: str = "contextual",
) -> List[Dict[str, Any]]:
    """Run retrieval-only comparison across configurations isolated from LLM generation."""
    cfg_list = configs or DEFAULT_RETRIEVAL_COMPARISON_CONFIGS
    corpus_docs = getattr(pipeline.vector_store, "_documents", []) or []
    summary_rows: List[Dict[str, Any]] = []

    for entry in cfg_list:
        name = entry["name"]
        cfg: RetrievalConfig = entry["config"]
        k = cfg.rerank_top_k if cfg.mode == "hybrid_rrf_rerank" else cfg.final_top_k

        per_q = []
        for item in dataset:
            t0 = time.perf_counter()
            docs, trace = pipeline.retrieve_with_trace(
                query=item["question"],
                config=cfg,
                chunking_strategy=chunking_strategy,
            )
            total_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            metrics = compute_retrieval_metrics(docs, corpus_docs, item, k=k)
            metrics["retrieval_ms"] = trace.get("retrieval_ms", 0.0)
            metrics["rerank_ms"] = trace.get("rerank_ms", 0.0)
            metrics["total_ms"] = total_ms
            per_q.append(metrics)

        n = max(len(per_q), 1)
        summary_rows.append(
            {
                "config_name": name,
                "mode": cfg.mode,
                "top_k": k,
                "recall_at_k": round(sum(r["recall_at_k"] for r in per_q) / n, 4),
                "precision_at_k": round(sum(r["precision_at_k"] for r in per_q) / n, 4),
                "mrr": round(sum(r["mrr"] for r in per_q) / n, 4),
                "ndcg_at_k": round(sum(r["ndcg_at_k"] for r in per_q) / n, 4),
                "context_precision": round(sum(r["context_precision"] for r in per_q) / n, 4),
                "context_recall": round(sum(r["context_recall"] for r in per_q) / n, 4),
                "avg_retrieval_ms": round(sum(r["retrieval_ms"] for r in per_q) / n, 2),
                "avg_rerank_ms": round(sum(r["rerank_ms"] for r in per_q) / n, 2),
                "avg_total_ms": round(sum(r["total_ms"] for r in per_q) / n, 2),
            }
        )

    return summary_rows
