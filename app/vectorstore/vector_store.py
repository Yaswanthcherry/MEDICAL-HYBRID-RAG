from typing import List, Dict, Any
import os


class VectorStore:
    """Abstract wrapper around a vector database (FAISS, ChromaDB, etc.).
    Subclass this to plug in a real embedding + ANN backend.
    """

    def __init__(self, persist_directory: str = None):
        env_dir = os.getenv("VECTORSTORE_DIR", "").strip()
        default_dir = env_dir or os.path.abspath(
            os.path.join(os.path.dirname(__file__), "../../data/vectorstore")
        )
        self.persist_directory = persist_directory or default_dir
        self._store = None  # lazy-initialised vector DB client

    # ── Core API ──────────────────────────────────────────────────────────────

    def build_from_documents(self, documents: List[Dict[str, Any]]):
        """Embed and index a list of document chunks."""
        raise NotImplementedError("Subclasses must implement build_from_documents")

    def similarity_search(self, query: str, top_k: int = 5) -> List[Dict[str, Any]]:
        """Return the top_k most similar documents for the given query."""
        raise NotImplementedError("Subclasses must implement similarity_search")

    def similarity_search_by_vector(
        self, query_vector, top_k: int = 5
    ) -> List[Dict[str, Any]]:
        """Return the top_k most similar documents for a pre-computed embedding vector."""
        raise NotImplementedError("Subclasses must implement similarity_search_by_vector")

    def persist(self):
        """Persist the vector store to disk."""
        raise NotImplementedError("Subclasses must implement persist")

    def load(self):
        """Load a persisted vector store from disk."""
        raise NotImplementedError("Subclasses must implement load")
