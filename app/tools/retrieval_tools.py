"""
Modular Typed Retrieval & Knowledge Graph Tools (Day 10).

Wraps DenseRetriever, BM25Retriever, HybridRetriever (+ Reranker), and GraphRetriever
as standalone callable tools with optional `patient_id` scoping and provenance retention.
"""
from __future__ import annotations

import re
from typing import Any, Callable, Dict, List, Optional

_VALID_PATIENT_RE = re.compile(r"^SYN-\d{3}$", re.IGNORECASE)


def _filter_by_patient_id(
    docs: List[Dict[str, Any]],
    patient_id: Optional[str],
    limit: int,
) -> List[Dict[str, Any]]:
    """Enforce strict patient_id scoping via document_id metadata (text fallback only if unannotated)."""
    if not patient_id or not docs:
        return docs[:limit]

    pid_norm = patient_id.strip().upper()
    pid_low = pid_norm.lower()
    exact_meta = [
        d for d in docs
        if str(d.get("document_id", "")).strip().upper() == pid_norm
        or str(d.get("patient_id", "")).strip().upper() == pid_norm
    ]
    if exact_meta:
        return exact_meta[:limit]

    # Text fallback strictly for chunks without document_id/patient_id metadata
    unannotated_matched = [
        d for d in docs
        if not d.get("document_id") and not d.get("patient_id")
        and pid_low in f"{d.get('enriched_text', '')} {d.get('original_text') or d.get('text', '')}".lower()
    ]
    return unannotated_matched[:limit]


def vector_search_tool(
    pipeline,
    query: str,
    top_k: int = 5,
    patient_id: Optional[str] = None,
) -> List[Dict[str, Any]]:
    """Dense vector similarity search over FAISS chunks."""
    fetch_k = max(top_k * 3, 12) if patient_id else top_k
    docs = pipeline.dense_retriever.retrieve_with_scores(query, top_k=fetch_k)
    docs = _filter_by_patient_id(docs, patient_id, limit=top_k)
    for d in docs:
        d.setdefault("retrieval_method", "vector_search")
        if "relevance_score" not in d and d.get("dense_score") is not None:
            d["relevance_score"] = round(float(d["dense_score"]), 5)
            d["relevance_scale"] = "dense_cosine_sim"
    return docs


def bm25_search_tool(
    pipeline,
    query: str,
    top_k: int = 5,
    patient_id: Optional[str] = None,
) -> List[Dict[str, Any]]:
    """Sparse lexical Okapi BM25 search for exact IDs, dosages, and test codes."""
    fetch_k = max(top_k * 3, 12) if patient_id else top_k
    docs = pipeline.bm25_retriever.retrieve_with_scores(query, top_k=fetch_k)
    docs = _filter_by_patient_id(docs, patient_id, limit=top_k)
    for d in docs:
        d.setdefault("retrieval_method", "bm25_search")
        if "relevance_score" not in d and d.get("bm25_norm_score") is not None:
            d["relevance_score"] = round(float(d["bm25_norm_score"]), 5)
            d["relevance_scale"] = "bm25_norm"
    return docs


def hybrid_search_tool(
    pipeline,
    query: str,
    top_k: int = 5,
    patient_id: Optional[str] = None,
    use_reranker: bool = True,
) -> List[Dict[str, Any]]:
    """Hybrid Dense + BM25 search via RRF with optional Cross-Encoder reranking."""
    cfg = getattr(pipeline, "retrieval_config", None)
    dense_k = max(getattr(cfg, "dense_top_k", 10), top_k * 2, 12)
    bm25_k = max(getattr(cfg, "bm25_top_k", 10), top_k * 2, 12)
    pool_k = max(dense_k, bm25_k, top_k * 3 if patient_id else top_k * 2)

    docs = pipeline.hybrid_retriever.retrieve(
        query,
        top_k=pool_k,
        dense_top_k=dense_k,
        bm25_top_k=bm25_k,
    )
    if patient_id:
        scoped = _filter_by_patient_id(docs, patient_id, limit=pool_k)
        # Only replace docs if patient chunks were found in pool; otherwise let evaluator detect gap
        if scoped:
            docs = scoped

    if use_reranker and getattr(pipeline, "reranker", None) is not None and docs:
        docs = pipeline.reranker.rerank(query, docs, top_k=top_k)
        for d in docs:
            d["retrieval_method"] = "hybrid_search_rerank"
            if d.get("rerank_prob") is not None:
                d["relevance_score"] = round(float(d["rerank_prob"]), 5)
                d["relevance_scale"] = "rerank_prob"
    else:
        docs = docs[:top_k]
        for d in docs:
            d.setdefault("retrieval_method", "hybrid_search")
            if "relevance_score" not in d and d.get("rrf_norm_score") is not None:
                d["relevance_score"] = round(float(d["rrf_norm_score"]), 5)
                d["relevance_scale"] = "rrf_norm"
    return docs


def graph_search_tool(
    pipeline,
    query: str,
    patient_id: Optional[str] = None,
) -> Dict[str, Any]:
    """Query the Neo4j / JSON Medical Knowledge Graph with optional patient_id scoping."""
    scoped_query = query
    if patient_id and _VALID_PATIENT_RE.match(patient_id.strip()):
        pid = patient_id.strip().upper()
        if pid.lower() not in (query or "").lower():
            scoped_query = f"{query} ({pid})"

    graph_res = pipeline.graph_retriever.retrieve(scoped_query)
    return graph_res


def build_default_tools(pipeline) -> Dict[str, Callable[..., Any]]:
    """Bind *pipeline* instance cleanly to each named Day 10 tool callable."""

    def _vector_search(query: str, top_k: int = 5, patient_id: Optional[str] = None) -> List[Dict[str, Any]]:
        return vector_search_tool(pipeline, query=query, top_k=top_k, patient_id=patient_id)

    def _bm25_search(query: str, top_k: int = 5, patient_id: Optional[str] = None) -> List[Dict[str, Any]]:
        return bm25_search_tool(pipeline, query=query, top_k=top_k, patient_id=patient_id)

    def _hybrid_search(query: str, top_k: int = 5, patient_id: Optional[str] = None) -> List[Dict[str, Any]]:
        return hybrid_search_tool(pipeline, query=query, top_k=top_k, patient_id=patient_id, use_reranker=True)

    def _graph_search(query: str, patient_id: Optional[str] = None) -> Dict[str, Any]:
        return graph_search_tool(pipeline, query=query, patient_id=patient_id)

    return {
        "vector_search": _vector_search,
        "bm25_search": _bm25_search,
        "hybrid_search": _hybrid_search,
        "graph_search": _graph_search,
    }
