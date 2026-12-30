from typing import Any, Dict, List, Optional


class DenseRetriever:
    """Dense semantic retriever – delegates to a VectorStore for ANN lookups."""

    def __init__(self, vector_store=None):
        self.vector_store = vector_store

    def retrieve(
        self,
        query: str,
        top_k: int = 5,
        metadata_filter: Optional[Dict[str, Any]] = None,
    ) -> List[Dict[str, Any]]:
        """Return top_k documents most semantically similar to *query*."""
        if self.vector_store is None:
            return []
        try:
            if metadata_filter is not None:
                try:
                    return self.vector_store.similarity_search(query, top_k, metadata_filter=metadata_filter)
                except TypeError:
                    pass
            return self.vector_store.similarity_search(query, top_k)
        except Exception:
            return []

    def retrieve_with_scores(
        self,
        query: str,
        top_k: int = 5,
        metadata_filter: Optional[Dict[str, Any]] = None,
    ) -> List[Dict[str, Any]]:
        """Return top_k documents annotated with `dense_score` in [0, 1] and `l2_distance`."""
        if self.vector_store is None:
            return []
        try:
            if hasattr(self.vector_store, "similarity_search_with_scores"):
                if metadata_filter is not None:
                    try:
                        return self.vector_store.similarity_search_with_scores(
                            query, top_k, metadata_filter=metadata_filter
                        )
                    except TypeError:
                        pass
                return self.vector_store.similarity_search_with_scores(query, top_k)
            docs = self.retrieve(query, top_k, metadata_filter=metadata_filter)
            return [
                {**d, "dense_rank": idx + 1, "dense_score": round(1.0 / (idx + 1), 5)}
                for idx, d in enumerate(docs)
            ]
        except Exception:
            return []

    def retrieve_by_vector(
        self,
        query_vector,
        top_k: int = 5,
        metadata_filter: Optional[Dict[str, Any]] = None,
    ) -> List[Dict[str, Any]]:
        """Return top_k documents most semantically similar to a pre-computed embedding vector."""
        if self.vector_store is None:
            return []
        try:
            if metadata_filter is not None:
                try:
                    return self.vector_store.similarity_search_by_vector(
                        query_vector, top_k, metadata_filter=metadata_filter
                    )
                except TypeError:
                    pass
            return self.vector_store.similarity_search_by_vector(query_vector, top_k)
        except Exception:
            return []

    def retrieve_by_vector_with_scores(
        self,
        query_vector,
        top_k: int = 5,
        metadata_filter: Optional[Dict[str, Any]] = None,
    ) -> List[Dict[str, Any]]:
        """Return top_k documents with similarity scores for a pre-computed embedding vector."""
        if self.vector_store is None:
            return []
        try:
            if hasattr(self.vector_store, "similarity_search_by_vector_with_scores"):
                if metadata_filter is not None:
                    try:
                        return self.vector_store.similarity_search_by_vector_with_scores(
                            query_vector, top_k, metadata_filter=metadata_filter
                        )
                    except TypeError:
                        pass
                return self.vector_store.similarity_search_by_vector_with_scores(
                    query_vector, top_k
                )
            docs = self.retrieve_by_vector(query_vector, top_k, metadata_filter=metadata_filter)
            return [
                {**d, "dense_rank": idx + 1, "dense_score": round(1.0 / (idx + 1), 5)}
                for idx, d in enumerate(docs)
            ]
        except Exception:
            return []
