import math
from collections import Counter
from typing import List, Dict, Any, Optional

from ingestion.document_processor import matches_metadata_filter


class BM25Retriever:
    """Sparse BM25 retriever implementing the Okapi BM25 ranking function."""

    def __init__(
        self,
        documents: List[Dict[str, Any]] = None,
        k1: float = 1.5,
        b: float = 0.75,
    ):
        self.k1 = k1
        self.b = b
        self.documents: List[Dict[str, Any]] = documents or []
        self._index: List[Counter] = []
        self._idf: Dict[str, float] = {}
        self._avg_dl: float = 0.0
        if self.documents:
            self._build_index()

    # ── Index ──────────────────────────────────────────────────────────────────

    def index_documents(self, documents: List[Dict[str, Any]]):
        """Replace the current index with *documents* and rebuild."""
        self.documents = documents
        self._build_index()

    def _tokenise(self, text: str) -> List[str]:
        return text.lower().split()

    def _build_index(self):
        tokenised = [
            self._tokenise(doc.get("enriched_text") or doc.get("text", ""))
            for doc in self.documents
        ]
        self._index = [Counter(tokens) for tokens in tokenised]
        self._avg_dl = sum(len(t) for t in tokenised) / max(len(tokenised), 1)

        N = len(self.documents)
        df: Dict[str, int] = {}
        for tokens in tokenised:
            for term in set(tokens):
                df[term] = df.get(term, 0) + 1

        self._idf = {
            term: math.log((N - freq + 0.5) / (freq + 0.5) + 1)
            for term, freq in df.items()
        }

    # ── Scoring ────────────────────────────────────────────────────────────────

    def _score(self, query_tokens: List[str], doc_idx: int) -> float:
        tf = self._index[doc_idx]
        dl = sum(tf.values())
        score = 0.0
        for term in query_tokens:
            if term not in tf:
                continue
            idf = self._idf.get(term, 0.0)
            freq = tf[term]
            score += idf * (freq * (self.k1 + 1)) / (
                freq + self.k1 * (1 - self.b + self.b * dl / self._avg_dl)
            )
        return score

    # ── Retrieval ──────────────────────────────────────────────────────────────

    def _filtered_indices(self, metadata_filter: Optional[Dict[str, Any]]) -> List[int]:
        if not metadata_filter:
            return list(range(len(self.documents)))
        return [
            i for i, doc in enumerate(self.documents)
            if matches_metadata_filter(doc, metadata_filter)
        ]

    def retrieve(
        self,
        query: str,
        top_k: int = 5,
        metadata_filter: Optional[Dict[str, Any]] = None,
    ) -> List[Dict[str, Any]]:
        """Return top_k documents ranked by BM25 score (with optional pre-scoring filter)."""
        if not self.documents:
            return []
        candidate_indices = self._filtered_indices(metadata_filter)
        if not candidate_indices:
            return []
        query_tokens = self._tokenise(query)
        scores = [
            (self._score(query_tokens, i), i) for i in candidate_indices
        ]
        scores.sort(key=lambda x: x[0], reverse=True)
        return [self.documents[i] for _, i in scores[:top_k]]

    def retrieve_with_scores(
        self,
        query: str,
        top_k: int = 5,
        metadata_filter: Optional[Dict[str, Any]] = None,
    ) -> List[Dict[str, Any]]:
        """Return top_k documents annotated with raw `bm25_score`, `bm25_norm_score` in [0, 1], and `bm25_rank`."""
        if not self.documents:
            return []
        candidate_indices = self._filtered_indices(metadata_filter)
        if not candidate_indices:
            return []
        query_tokens = self._tokenise(query)
        scored = [
            (self._score(query_tokens, i), i) for i in candidate_indices
        ]
        scored.sort(key=lambda x: x[0], reverse=True)
        top_scored = scored[:top_k]
        max_sc = top_scored[0][0] if top_scored else 0.0
        results: List[Dict[str, Any]] = []
        for rank, (sc, idx) in enumerate(top_scored, 1):
            item = dict(self.documents[idx])
            item["bm25_score"] = round(float(sc), 5)
            item["bm25_norm_score"] = round(float(sc / max_sc), 5) if max_sc > 0 else 0.0
            item["bm25_rank"] = rank
            results.append(item)
        return results
