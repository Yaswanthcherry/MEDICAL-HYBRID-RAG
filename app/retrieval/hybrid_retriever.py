from typing import Any, Dict, List, Optional
from .bm25_retriever import BM25Retriever
from .dense_retriever import DenseRetriever


def _min_max_normalize(values: List[float]) -> List[float]:
    """Normalize a list of scores to [0.0, 1.0]."""
    if not values:
        return []
    lo = min(values)
    hi = max(values)
    if hi > lo:
        return [(v - lo) / (hi - lo) for v in values]
    return [1.0 if hi > 0 else 0.0 for _ in values]


class HybridRetriever:
    """Combines dense and BM25 retrieval using either Reciprocal Rank Fusion (RRF)
    or Min-Max Normalized Weighted Linear Score Fusion.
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

    @staticmethod
    def _doc_key(doc: Dict[str, Any]) -> str:
        return doc.get("chunk_id") or (doc.get("source", "") + "::" + doc.get("text", "")[:80])

    @staticmethod
    def _call_dense(dense_retriever, query: str, k: int, metadata_filter: Optional[Dict[str, Any]]):
        if not dense_retriever:
            return []
        fn = (
            dense_retriever.retrieve_with_scores
            if hasattr(dense_retriever, "retrieve_with_scores")
            else dense_retriever.retrieve
        )
        if metadata_filter is not None:
            try:
                return fn(query, k, metadata_filter=metadata_filter)
            except TypeError:
                pass
        return fn(query, k)

    @staticmethod
    def _call_bm25(bm25_retriever, query: str, k: int, metadata_filter: Optional[Dict[str, Any]]):
        if not bm25_retriever:
            return []
        fn = (
            bm25_retriever.retrieve_with_scores
            if hasattr(bm25_retriever, "retrieve_with_scores")
            else bm25_retriever.retrieve
        )
        if metadata_filter is not None:
            try:
                return fn(query, k, metadata_filter=metadata_filter)
            except TypeError:
                pass
        return fn(query, k)

    def retrieve(
        self,
        query: str,
        top_k: int = 5,
        dense_top_k: Optional[int] = None,
        bm25_top_k: Optional[int] = None,
        metadata_filter: Optional[Dict[str, Any]] = None,
    ) -> List[Dict[str, Any]]:
        """Retrieve and fuse results from both retrievers via RRF.

        Gracefully degrades when only one retriever has indexed documents.
        Applies *metadata_filter* pre-fusion when supplied.
        """
        d_k = dense_top_k if dense_top_k is not None else top_k * 2
        b_k = bm25_top_k if bm25_top_k is not None else top_k * 2

        dense_results = self._call_dense(self.dense, query, d_k, metadata_filter)
        bm25_results = self._call_bm25(self.bm25, query, b_k, metadata_filter)

        if not dense_results and not bm25_results:
            return []

        if not dense_results:
            return [
                {**doc, "rrf_score": None, "rrf_rank": rank + 1,
                 "dense_rank": None, "bm25_rank": rank + 1}
                for rank, doc in enumerate(bm25_results[:top_k])
            ]

        if not bm25_results:
            return [
                {**doc, "rrf_score": None, "rrf_rank": rank + 1,
                 "dense_rank": rank + 1, "bm25_rank": None}
                for rank, doc in enumerate(dense_results[:top_k])
            ]

        scores: Dict[str, float] = {}
        doc_map: Dict[str, Dict[str, Any]] = {}
        dense_ranks: Dict[str, int] = {}
        bm25_ranks: Dict[str, int] = {}
        dense_scores: Dict[str, float] = {}
        bm25_scores: Dict[str, float] = {}

        for rank, doc in enumerate(dense_results):
            key = self._doc_key(doc)
            scores[key] = scores.get(key, 0.0) + self._rrf_score(rank)
            doc_map[key] = doc
            dense_ranks[key] = rank + 1
            if "dense_score" in doc:
                dense_scores[key] = float(doc["dense_score"])

        for rank, doc in enumerate(bm25_results):
            key = self._doc_key(doc)
            scores[key] = scores.get(key, 0.0) + self._rrf_score(rank)
            if key not in doc_map:
                doc_map[key] = doc
            bm25_ranks[key] = rank + 1
            if "bm25_score" in doc:
                bm25_scores[key] = float(doc["bm25_score"])

        max_possible_rrf = 2.0 / (self.rrf_k + 1)
        ranked = sorted(scores.items(), key=lambda x: x[1], reverse=True)
        results = []
        for rank_idx, (k, score) in enumerate(ranked[:top_k]):
            item = dict(doc_map[k])
            item["rrf_score"] = round(score, 5)
            item["rrf_norm_score"] = round(min(1.0, score / max_possible_rrf), 5)
            item["rrf_rank"] = rank_idx + 1
            item["dense_rank"] = dense_ranks.get(k, None)
            item["bm25_rank"] = bm25_ranks.get(k, None)
            if k in dense_scores:
                item["dense_score"] = round(dense_scores[k], 5)
            if k in bm25_scores:
                item["bm25_score"] = round(bm25_scores[k], 5)
            results.append(item)
        return results

    def retrieve_weighted(
        self,
        query: str,
        dense_top_k: int = 10,
        bm25_top_k: int = 10,
        final_top_k: int = 5,
        dense_weight: float = 0.5,
        bm25_weight: float = 0.5,
        metadata_filter: Optional[Dict[str, Any]] = None,
    ) -> List[Dict[str, Any]]:
        """Fuse dense and BM25 scores via min-max normalization and linear weighting:
            S(d) = alpha * S_dense_norm(d) + (1 - alpha) * S_bm25_norm(d)
        """
        dense_results = self._call_dense(self.dense, query, dense_top_k, metadata_filter)
        bm25_results = self._call_bm25(self.bm25, query, bm25_top_k, metadata_filter)

        if not dense_results and not bm25_results:
            return []

        w_sum = max(dense_weight + bm25_weight, 1e-9)
        alpha = dense_weight / w_sum
        beta = bm25_weight / w_sum

        d_raw = [float(d.get("dense_score", 0.0)) for d in dense_results]
        b_raw = [float(d.get("bm25_score", 0.0)) for d in bm25_results]
        d_norm = _min_max_normalize(d_raw)
        b_norm = _min_max_normalize(b_raw)

        doc_map: Dict[str, Dict[str, Any]] = {}
        d_norm_map: Dict[str, float] = {}
        b_norm_map: Dict[str, float] = {}
        d_raw_map: Dict[str, float] = {}
        b_raw_map: Dict[str, float] = {}
        d_rank_map: Dict[str, int] = {}
        b_rank_map: Dict[str, int] = {}

        for rank, (doc, dn) in enumerate(zip(dense_results, d_norm), 1):
            key = self._doc_key(doc)
            doc_map[key] = doc
            d_norm_map[key] = dn
            d_raw_map[key] = float(doc.get("dense_score", 0.0))
            d_rank_map[key] = rank

        for rank, (doc, bn) in enumerate(zip(bm25_results, b_norm), 1):
            key = self._doc_key(doc)
            if key not in doc_map:
                doc_map[key] = doc
            b_norm_map[key] = bn
            b_raw_map[key] = float(doc.get("bm25_score", 0.0))
            b_rank_map[key] = rank

        scored_keys = []
        for key in doc_map:
            s_d = d_norm_map.get(key, 0.0)
            s_b = b_norm_map.get(key, 0.0)
            fused = alpha * s_d + beta * s_b
            scored_keys.append((key, fused))

        scored_keys.sort(key=lambda x: x[1], reverse=True)
        results: List[Dict[str, Any]] = []
        for rank_idx, (key, fused_score) in enumerate(scored_keys[:final_top_k], 1):
            item = dict(doc_map[key])
            item["weighted_score"] = round(float(fused_score), 5)
            item["weighted_rank"] = rank_idx
            item["dense_norm_score"] = round(d_norm_map.get(key, 0.0), 5)
            item["bm25_norm_score"] = round(b_norm_map.get(key, 0.0), 5)
            if key in d_raw_map:
                item["dense_score"] = round(d_raw_map[key], 5)
            if key in b_raw_map:
                item["bm25_score"] = round(b_raw_map[key], 5)
            item["dense_rank"] = d_rank_map.get(key)
            item["bm25_rank"] = b_rank_map.get(key)
            results.append(item)
        return results
