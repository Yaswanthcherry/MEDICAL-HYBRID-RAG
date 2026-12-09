"""
Multi-Query Retriever with RRF Fusion, Chunk Deduplication, and Cross-Encoder Reranking.
"""
from __future__ import annotations

import re
import time
from typing import Any, Dict, List, Optional, Tuple

from .hybrid_retriever import HybridRetriever
from .query_rewriter import _strip_reasoning_tags
from .reranker import CrossEncoderReranker


def _normalize_text(text: str) -> str:
    return re.sub(r"\s+", " ", (text or "").strip().lower())


def _chunk_dedup_key(doc: Dict[str, Any]) -> str:
    """Build a deterministic deduplication key from chunk ID/offset or normalized text."""
    if "chunk_id" in doc and doc["chunk_id"] is not None:
        return f"id::{doc['chunk_id']}"
    norm = _normalize_text(doc.get("text", ""))
    return f"txt::{norm[:220]}"


class MultiQueryRetriever:
    """Generates multiple clinical search perspectives, runs Hybrid Retrieval on each,
    fuses all ranked lists via RRF (k=60), deduplicates chunks, and optionally
    applies a Cross-Encoder Reranker to select the final top-K chunks.
    """

    SUBQUERY_PROMPT = (
        "You are a medical information retrieval assistant.\n"
        "Generate {num_queries} distinct, search-friendly medical sub-queries that capture "
        "different clinical perspectives, synonyms, lab biomarkers, or guideline phrasings "
        "to retrieve evidence for the user's question.\n\n"
        "Rules:\n"
        "1. Preserve any patient names or document IDs (e.g., SYN-001, SYN-002, SYN-003).\n"
        "2. Each sub-query should target complementary clinical terms (e.g., layman term, "
        "standard medical term, specific test/biomarker).\n"
        "3. Output ONLY {num_queries} lines, one sub-query per line, without numbering or bullets.\n\n"
        "Question: {query}\n"
        "Sub-queries:"
    )

    def __init__(
        self,
        hybrid_retriever: HybridRetriever,
        llm=None,
        reranker: Optional[CrossEncoderReranker] = None,
        num_queries: int = 4,
        rrf_k: int = 60,
    ):
        self.hybrid_retriever = hybrid_retriever
        self.llm = llm
        self.reranker = reranker
        self.num_queries = max(3, min(num_queries, 4))
        self.rrf_k = rrf_k
        self.last_sub_queries: List[str] = []

    def generate_sub_queries(self, query: str) -> List[str]:
        """Generate 3-4 diverse medical search sub-queries via LLM."""
        base = (query or "").strip()
        if not base:
            self.last_sub_queries = []
            return []

        if self.llm is None:
            self.last_sub_queries = [base]
            return [base]

        prompt = self.SUBQUERY_PROMPT.format(num_queries=self.num_queries, query=base)
        candidates: List[str] = []
        try:
            raw = self.llm.generate(prompt)
            cleaned = _strip_reasoning_tags(raw)
            for line in cleaned.splitlines():
                line = line.strip()
                # Strip numbering / bullets like "1. ", "- ", "* "
                line = re.sub(r"^(?:\d+[.)]\s*|[-*•]\s*)", "", line).strip().strip("\"'")
                if line and len(line) > 3:
                    candidates.append(line)
        except Exception:
            pass

        # Deduplicate while preserving order; always keep original query as anchor if < num_queries
        seen = set()
        unique: List[str] = []
        for q in [base] + candidates:
            norm = q.lower()
            if norm not in seen:
                seen.add(norm)
                unique.append(q)
            if len(unique) >= self.num_queries:
                break

        self.last_sub_queries = unique
        return unique

    def retrieve(
        self,
        query: str,
        top_k: int = 5,
        use_reranker: bool = True,
        sub_queries: Optional[List[str]] = None,
    ) -> List[Dict[str, Any]]:
        """Retrieve chunks via multi-query expansion, hybrid search, RRF fusion,
        deduplication, and optional cross-encoder reranking.
        """
        results, _ = self.retrieve_with_details(
            query=query,
            top_k=top_k,
            use_reranker=use_reranker,
            sub_queries=sub_queries,
        )
        return results

    def retrieve_with_details(
        self,
        query: str,
        top_k: int = 5,
        use_reranker: bool = True,
        sub_queries: Optional[List[str]] = None,
    ) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
        """Return (final_chunks, metadata_dict) including generated sub-queries."""
        t_ret0 = time.perf_counter()
        queries = sub_queries if sub_queries is not None else self.generate_sub_queries(query)
        if not queries:
            return [], {"sub_queries": [], "candidate_count": 0, "retrieval_ms": 0.0, "rerank_ms": 0.0}

        self.last_sub_queries = list(queries)
        per_query_k = max(top_k * 2, 10)

        scores: Dict[str, float] = {}
        doc_map: Dict[str, Dict[str, Any]] = {}
        matched_queries: Dict[str, List[str]] = {}

        for sq in queries:
            hits = self.hybrid_retriever.retrieve(sq, top_k=per_query_k)
            seen_in_list = set()
            for rank, doc in enumerate(hits):
                key = _chunk_dedup_key(doc)
                if key in seen_in_list:
                    continue
                seen_in_list.add(key)
                scores[key] = scores.get(key, 0.0) + 1.0 / (self.rrf_k + rank + 1)
                if key not in doc_map:
                    doc_map[key] = dict(doc)
                matched_queries.setdefault(key, []).append(sq)

        ranked = sorted(scores.items(), key=lambda x: x[1], reverse=True)
        fused: List[Dict[str, Any]] = []
        for idx, (key, score) in enumerate(ranked, 1):
            item = dict(doc_map[key])
            item["rrf_score"] = round(score, 5)
            item["rrf_rank"] = idx
            item["matched_sub_queries"] = matched_queries.get(key, [])
            fused.append(item)

        retrieval_ms = round((time.perf_counter() - t_ret0) * 1000.0, 2)

        rerank_ms = 0.0
        if use_reranker and self.reranker is not None and fused:
            t_rr0 = time.perf_counter()
            candidate_pool = fused[: max(top_k * 3, 15)]
            final_docs = self.reranker.rerank(query, candidate_pool, top_k=top_k)
            rerank_ms = round((time.perf_counter() - t_rr0) * 1000.0, 2)
        else:
            final_docs = fused[:top_k]

        meta = {
            "sub_queries": queries,
            "candidate_count": len(fused),
            "reranked": bool(use_reranker and self.reranker is not None and fused),
            "retrieval_ms": retrieval_ms,
            "rerank_ms": rerank_ms,
        }
        return final_docs, meta
