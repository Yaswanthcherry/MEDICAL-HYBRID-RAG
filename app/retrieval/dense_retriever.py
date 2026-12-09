from typing import List, Dict, Any


class DenseRetriever:
    """Dense semantic retriever – delegates to a VectorStore for ANN lookups."""

    def __init__(self, vector_store=None):
        self.vector_store = vector_store

    def retrieve(self, query: str, top_k: int = 5) -> List[Dict[str, Any]]:
        """Return top_k documents most semantically similar to *query*."""
        if self.vector_store is None:
            return []
        try:
            return self.vector_store.similarity_search(query, top_k)
        except Exception:
            return []

    def retrieve_by_vector(self, query_vector, top_k: int = 5) -> List[Dict[str, Any]]:
        """Return top_k documents most semantically similar to a pre-computed embedding vector."""
        if self.vector_store is None:
            return []
        try:
            return self.vector_store.similarity_search_by_vector(query_vector, top_k)
        except Exception:
            return []
