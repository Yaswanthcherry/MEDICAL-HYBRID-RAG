"""
FAISS-backed vector store using sentence-transformers for embedding.
"""
from __future__ import annotations

import os
import pickle
from typing import Any, Dict, List

import faiss
import numpy as np

from vectorstore.vector_store import VectorStore


class FAISSVectorStore(VectorStore):
    """Concrete VectorStore backed by FAISS (flat L2 index).

    Embeddings are produced by a SentenceTransformer model so no external
    API key is required.
    """

    DEFAULT_MODEL = "all-MiniLM-L6-v2"

    def __init__(
        self,
        persist_directory: str = None,
        model_name: str = DEFAULT_MODEL,
    ):
        super().__init__(persist_directory=persist_directory)
        self.model_name = model_name
        self._model = None          # lazy-loaded
        self._index: faiss.Index | None = None
        self._documents: List[Dict[str, Any]] = []

    # ── Internal helpers ──────────────────────────────────────────────────────

    @property
    def _embedding_model(self):
        if self._model is None:
            from sentence_transformers import SentenceTransformer
            self._model = SentenceTransformer(self.model_name)
        return self._model

    def _embed(self, texts: List[str]) -> np.ndarray:
        embeddings = self._embedding_model.encode(
            texts, convert_to_numpy=True, show_progress_bar=False
        )
        return embeddings.astype("float32")

    # ── VectorStore API ───────────────────────────────────────────────────────

    def build_from_documents(self, documents: List[Dict[str, Any]]):
        """Embed and index a list of document chunks."""
        if not documents:
            return
        self._documents = documents
        texts = [doc["text"] for doc in documents]
        vectors = self._embed(texts)
        dim = vectors.shape[1]
        self._index = faiss.IndexFlatL2(dim)
        self._index.add(vectors)

    def add_documents(self, documents: List[Dict[str, Any]]):
        """Add more documents to an existing index (incremental ingestion)."""
        if not documents:
            return
        texts = [doc["text"] for doc in documents]
        vectors = self._embed(texts)
        if self._index is None:
            dim = vectors.shape[1]
            self._index = faiss.IndexFlatL2(dim)
        self._index.add(vectors)
        self._documents.extend(documents)

    def similarity_search(self, query: str, top_k: int = 5) -> List[Dict[str, Any]]:
        """Return the top_k most similar documents for *query*."""
        if self._index is None or not self._documents:
            return []
        query_vec = self._embed([query])
        k = min(top_k, len(self._documents))
        _, indices = self._index.search(query_vec, k)
        return [self._documents[i] for i in indices[0] if i < len(self._documents)]

    # ── Persistence ───────────────────────────────────────────────────────────

    def persist(self):
        os.makedirs(self.persist_directory, exist_ok=True)
        faiss.write_index(
            self._index,
            os.path.join(self.persist_directory, "index.faiss"),
        )
        with open(os.path.join(self.persist_directory, "docs.pkl"), "wb") as f:
            pickle.dump(self._documents, f)

    def load(self):
        idx_path = os.path.join(self.persist_directory, "index.faiss")
        docs_path = os.path.join(self.persist_directory, "docs.pkl")
        if not (os.path.exists(idx_path) and os.path.exists(docs_path)):
            return False
        self._index = faiss.read_index(idx_path)
        with open(docs_path, "rb") as f:
            self._documents = pickle.load(f)
        return True

    @property
    def document_count(self) -> int:
        return len(self._documents)
