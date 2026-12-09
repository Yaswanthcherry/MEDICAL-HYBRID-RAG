from typing import List, Dict, Any
from .dense_retriever import DenseRetriever
from .bm25_retriever import BM25Retriever


class HybridRetriever:
    """Combines dense and BM25 retrieval using Reciprocal Rank Fusion (RRF).

    RRF merges ranked lists from both retrievers without score normalisation,
    making it robust to heterogeneous similarity scales.

    Reference: Cormack et al., SIGIR 2009.
    """

    def __init__(
        self,
        dense_retriever: DenseRetriever,
        bm25_retriever: BM25Retriever,
        rrf_k: int = 60,
    ):
        self.dense = dense_retriever
        self.bm25 = bm25_retriever
        self.rrf_k = rrf_k

    def _rrf_score(self, rank: int) -> float:
        """Compute RRF score for a document at *rank* (0-indexed)."""
        return 1.0 / (self.rrf_k + rank + 1)

    def retrieve(self, query: str, top_k: int = 5) -> List[Dict[str, Any]]:
        """Retrieve and fuse results from both retrievers via RRF.

        Gracefully degrades when only one retriever has indexed documents:
        - If both have results  → full RRF fusion.
        - If only one has results → returns that retriever's results directly
          with appropriate rank metadata filled in.
        - If neither has results → returns [].
        """
        dense_results = self.dense.retrieve(query, top_k * 2) if self.dense else []
        bm25_results = self.bm25.retrieve(query, top_k * 2) if self.bm25 else []

        # Graceful single-retriever fallback
        if not dense_results and not bm25_results:
            return []

        if not dense_results:
            # Only BM25 has results — return directly with bm25_rank metadata
            return [
                {**doc, "rrf_score": None, "rrf_rank": rank + 1,
                 "dense_rank": None, "bm25_rank": rank + 1}
                for rank, doc in enumerate(bm25_results[:top_k])
            ]

        if not bm25_results:
            # Only dense has results — return directly with dense_rank metadata
            return [
                {**doc, "rrf_score": None, "rrf_rank": rank + 1,
                 "dense_rank": rank + 1, "bm25_rank": None}
                for rank, doc in enumerate(dense_results[:top_k])
            ]

        # Full RRF fusion
        scores: Dict[str, float] = {}
        doc_map: Dict[str, Dict[str, Any]] = {}
        dense_ranks: Dict[str, int] = {}
        bm25_ranks: Dict[str, int] = {}

        for rank, doc in enumerate(dense_results):
            key = doc.get("chunk_id") or (doc.get("source", "") + "::" + doc.get("text", "")[:80])
            scores[key] = scores.get(key, 0.0) + self._rrf_score(rank)
            doc_map[key] = doc
            dense_ranks[key] = rank + 1

        for rank, doc in enumerate(bm25_results):
            key = doc.get("chunk_id") or (doc.get("source", "") + "::" + doc.get("text", "")[:80])
            scores[key] = scores.get(key, 0.0) + self._rrf_score(rank)
            doc_map[key] = doc
            bm25_ranks[key] = rank + 1

        ranked = sorted(scores.items(), key=lambda x: x[1], reverse=True)
        results = []
        for rank_idx, (k, score) in enumerate(ranked[:top_k]):
            item = dict(doc_map[k])
            item["rrf_score"] = round(score, 5)
            item["rrf_rank"] = rank_idx + 1
            item["dense_rank"] = dense_ranks.get(k, None)
            item["bm25_rank"] = bm25_ranks.get(k, None)
            results.append(item)
        return results
