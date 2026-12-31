"""
FAISS-backed vector store using sentence-transformers for embedding,
with an optimized NumPy FlatL2 fallback if FAISS is not installed.
"""
from __future__ import annotations

import json
import os
import pickle
import threading
import time
from typing import Any, Dict, List, Optional

import numpy as np

from ingestion.document_processor import matches_metadata_filter
from vectorstore.vector_store import VectorStore

try:
    import faiss
    _HAS_FAISS = True
except (ImportError, Exception):
    _HAS_FAISS = False


class FAISSVectorStore(VectorStore):
    """Concrete VectorStore backed by FAISS (flat L2 index) with automatic
    NumPy exact L2 fallback for maximum compatibility.

    Embeddings are produced by a SentenceTransformer model (all-MiniLM-L6-v2)
    running locally with zero external API requirements.
    """

    DEFAULT_MODEL = "all-MiniLM-L6-v2"

    def __init__(
        self,
        persist_directory: str = None,
        model_name: str = DEFAULT_MODEL,
    ):
        super().__init__(persist_directory=persist_directory)
        self.model_name = model_name
        self._model = None
        self._index = None
        self._vectors: Optional[np.ndarray] = None
        self._documents: List[Dict[str, Any]] = []
        self._parent_store: Dict[str, Dict[str, Any]] = {}
        self._has_faiss = _HAS_FAISS
        self._io_lock = threading.RLock()

    # ── Internal helpers ──────────────────────────────────────────────────────

    @property
    def has_faiss(self) -> bool:
        return self._has_faiss

    @property
    def _embedding_model(self):
        if self._model is None:
            from sentence_transformers import SentenceTransformer
            self._model = SentenceTransformer(self.model_name)
        return self._model

    def _embed(self, texts: List[str], batch_size: int = 32) -> np.ndarray:
        embeddings = self._embedding_model.encode(
            texts,
            batch_size=max(1, int(batch_size)),
            convert_to_numpy=True,
            show_progress_bar=False,
        )
        return embeddings.astype("float32")

    # ── VectorStore API ───────────────────────────────────────────────────────

    def build_from_documents(self, documents: List[Dict[str, Any]], batch_size: int = 32):
        """Embed and index a list of document chunks."""
        if not documents:
            return
        self._documents = list(documents)
        texts = [doc.get("enriched_text") or doc.get("text", "") for doc in documents]
        vectors = self._embed(texts, batch_size=batch_size)
        self._vectors = vectors

        if self._has_faiss:
            try:
                dim = vectors.shape[1]
                self._index = faiss.IndexFlatL2(dim)
                self._index.add(vectors)
            except Exception:
                self._has_faiss = False
                self._index = None

    def add_documents(self, documents: List[Dict[str, Any]], batch_size: int = 32):
        """Add more documents to an existing index (incremental ingestion)."""
        if not documents:
            return
        texts = [doc.get("enriched_text") or doc.get("text", "") for doc in documents]
        new_vectors = self._embed(texts, batch_size=batch_size)

        if self._vectors is None:
            self._vectors = new_vectors
        else:
            self._vectors = np.vstack([self._vectors, new_vectors])

        if self._has_faiss:
            try:
                if self._index is None:
                    dim = self._vectors.shape[1]
                    self._index = faiss.IndexFlatL2(dim)
                    self._index.add(self._vectors)
                else:
                    self._index.add(new_vectors)
            except Exception:
                self._has_faiss = False
                self._index = None

        self._documents.extend(documents)

    def similarity_search(
        self,
        query: str,
        top_k: int = 5,
        metadata_filter: Optional[Dict[str, Any]] = None,
    ) -> List[Dict[str, Any]]:
        """Return the top_k most similar documents for *query*."""
        if not self._documents or (self._index is None and self._vectors is None):
            return []

        query_vec = self._embed([query])
        return self.similarity_search_by_vector(
            query_vec, top_k=top_k, metadata_filter=metadata_filter
        )

    def similarity_search_with_scores(
        self,
        query: str,
        top_k: int = 5,
        metadata_filter: Optional[Dict[str, Any]] = None,
    ) -> List[Dict[str, Any]]:
        """Return top_k documents annotated with L2 distance and [0, 1] cosine similarity."""
        if not self._documents or (self._index is None and self._vectors is None):
            return []

        query_vec = self._embed([query])
        return self.similarity_search_by_vector_with_scores(
            query_vec, top_k=top_k, metadata_filter=metadata_filter
        )

    def similarity_search_by_vector(
        self,
        query_vector: np.ndarray,
        top_k: int = 5,
        metadata_filter: Optional[Dict[str, Any]] = None,
    ) -> List[Dict[str, Any]]:
        """Return the top_k most similar documents for a pre-computed embedding vector."""
        scored = self.similarity_search_by_vector_with_scores(
            query_vector, top_k=top_k, metadata_filter=metadata_filter
        )
        return [
            {k: v for k, v in d.items() if k not in ("l2_distance", "dense_score", "dense_rank")}
            for d in scored
        ]

    def similarity_search_by_vector_with_scores(
        self,
        query_vector: np.ndarray,
        top_k: int = 5,
        metadata_filter: Optional[Dict[str, Any]] = None,
    ) -> List[Dict[str, Any]]:
        """Return top_k documents with `l2_distance` and normalized `[0, 1]` similarity `dense_score`.

        Since SentenceTransformer (`all-MiniLM-L6-v2`) vectors are L2-normalized,
        squared L2 distance relates to cosine similarity via:
            cos_sim = 1 - (l2_sq / 2)
        Clamped cleanly to [0.0, 1.0]. Applies *metadata_filter* pre-ranking when set.
        """
        if not self._documents or (self._index is None and self._vectors is None):
            return []

        query_vec = np.asarray(query_vector, dtype="float32")
        if query_vec.ndim == 1:
            query_vec = query_vec.reshape(1, -1)

        allowed_indices: Optional[List[int]] = None
        if metadata_filter:
            allowed_indices = [
                idx
                for idx, doc in enumerate(self._documents)
                if matches_metadata_filter(doc, metadata_filter)
            ]
            if not allowed_indices:
                return []

        k = min(top_k, len(allowed_indices) if allowed_indices is not None else len(self._documents))
        dists: Optional[List[float]] = None
        idxs: Optional[List[int]] = None

        # Pre-filtered exact vector scoring over allowed candidates only
        if allowed_indices is not None and self._vectors is not None:
            sub_vecs = self._vectors[allowed_indices]
            diff = sub_vecs - query_vec[0]
            sq_dists = np.sum(diff ** 2, axis=1)
            local_top = np.argsort(sq_dists)[:k]
            idxs = [int(allowed_indices[li]) for li in local_top]
            dists = [float(sq_dists[li]) for li in local_top]

        # 1. Native FAISS execution when unfiltered (or index-only fallback)
        if idxs is None and self._has_faiss and self._index is not None:
            try:
                search_k = len(self._documents) if allowed_indices is not None else k
                raw_dists, raw_indices = self._index.search(query_vec, search_k)
                if allowed_indices is not None:
                    allowed_set = set(allowed_indices)
                    filtered_pairs = [
                        (int(i), float(d))
                        for i, d in zip(raw_indices[0], raw_dists[0])
                        if int(i) in allowed_set
                    ][:k]
                    idxs = [p[0] for p in filtered_pairs]
                    dists = [p[1] for p in filtered_pairs]
                else:
                    dists = [float(d) for d in raw_dists[0]]
                    idxs = [int(i) for i in raw_indices[0]]
            except Exception:
                dists, idxs = None, None

        # 2. Optimized NumPy FlatL2 fallback (identical mathematical results)
        if idxs is None and self._vectors is not None:
            diff = self._vectors - query_vec[0]
            sq_dists = np.sum(diff ** 2, axis=1)
            top_indices = np.argsort(sq_dists)[:k]
            idxs = [int(i) for i in top_indices]
            dists = [float(sq_dists[i]) for i in idxs]

        if idxs is None or dists is None:
            return []

        results: List[Dict[str, Any]] = []
        for rank, (i, l2_sq) in enumerate(zip(idxs, dists), 1):
            if 0 <= i < len(self._documents):
                item = dict(self._documents[i])
                cos_sim = max(0.0, min(1.0, 1.0 - float(l2_sq) / 2.0))
                item["l2_distance"] = round(float(l2_sq), 5)
                item["dense_score"] = round(cos_sim, 5)
                item["dense_rank"] = rank
                results.append(item)
        return results

    # ── Parent Store Helpers ──────────────────────────────────────────────────

    def set_parent_store(self, parent_store: Dict[str, Dict[str, Any]]):
        """Merge or set parent chunks keyed by parent_id."""
        if parent_store:
            self._parent_store.update(parent_store)

    def get_parent(self, parent_id: str) -> Optional[Dict[str, Any]]:
        """Retrieve a parent chunk dictionary by parent_id."""
        return self._parent_store.get(parent_id)

    @property
    def parent_store(self) -> Dict[str, Dict[str, Any]]:
        return self._parent_store

    # ── Persistence ───────────────────────────────────────────────────────────

    @staticmethod
    def _atomic_write_bytes(target_path: str, writer_fn) -> None:
        tmp_path = f"{target_path}.tmp"
        writer_fn(tmp_path)
        os.replace(tmp_path, target_path)

    def persist(self):
        with self._io_lock:
            os.makedirs(self.persist_directory, exist_ok=True)
            docs_path = os.path.join(self.persist_directory, "docs.pkl")
            vecs_path = os.path.join(self.persist_directory, "vectors.npy")
            parent_path = os.path.join(self.persist_directory, "parent_store.json")
            idx_path = os.path.join(self.persist_directory, "index.faiss")
            manifest_path = os.path.join(self.persist_directory, "manifest.json")

            def _write_docs(tmp_p: str) -> None:
                with open(tmp_p, "wb") as f:
                    pickle.dump(self._documents, f)

            self._atomic_write_bytes(docs_path, _write_docs)

            if self._vectors is not None:
                def _write_vecs(tmp_p: str) -> None:
                    with open(tmp_p, "wb") as f:
                        np.save(f, self._vectors)

                self._atomic_write_bytes(vecs_path, _write_vecs)

            if self._parent_store:
                def _write_parents(tmp_p: str) -> None:
                    with open(tmp_p, "w", encoding="utf-8") as f:
                        json.dump(self._parent_store, f, ensure_ascii=False, indent=2)

                self._atomic_write_bytes(parent_path, _write_parents)

            faiss_written = False
            if self._has_faiss and self._index is not None:
                try:
                    self._atomic_write_bytes(idx_path, lambda tmp_p: faiss.write_index(self._index, tmp_p))
                    faiss_written = True
                except Exception:
                    pass

            manifest = {
                "format_version": "1.0",
                "schema_version": 28,
                "document_count": len(self._documents),
                "has_vectors": self._vectors is not None,
                "has_faiss": faiss_written,
                "model_name": self.model_name,
                "updated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            }

            def _write_manifest(tmp_p: str) -> None:
                with open(tmp_p, "w", encoding="utf-8") as f:
                    json.dump(manifest, f, ensure_ascii=False, indent=2)

            self._atomic_write_bytes(manifest_path, _write_manifest)

    def get_manifest(self) -> Optional[Dict[str, Any]]:
        manifest_path = os.path.join(self.persist_directory, "manifest.json")
        if not os.path.exists(manifest_path):
            return None
        try:
            with open(manifest_path, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            return None

    def load(self) -> bool:
        with self._io_lock:
            idx_path = os.path.join(self.persist_directory, "index.faiss")
            docs_path = os.path.join(self.persist_directory, "docs.pkl")
            vecs_path = os.path.join(self.persist_directory, "vectors.npy")
            parent_path = os.path.join(self.persist_directory, "parent_store.json")

            if not os.path.exists(docs_path):
                return False

            try:
                with open(docs_path, "rb") as f:
                    self._documents = pickle.load(f)
            except Exception:
                return False

            if os.path.exists(parent_path):
                try:
                    with open(parent_path, "r", encoding="utf-8") as f:
                        self._parent_store = json.load(f)
                except Exception:
                    self._parent_store = {}

            if os.path.exists(vecs_path):
                try:
                    with open(vecs_path, "rb") as f:
                        self._vectors = np.load(f)
                except Exception:
                    pass

            if self._has_faiss and os.path.exists(idx_path):
                try:
                    self._index = faiss.read_index(idx_path)
                    return True
                except Exception:
                    pass

            # If index.faiss couldn't load but vectors.npy exists, rebuild FAISS index
            if self._has_faiss and self._vectors is not None:
                try:
                    dim = self._vectors.shape[1]
                    self._index = faiss.IndexFlatL2(dim)
                    self._index.add(self._vectors)
                    return True
                except Exception:
                    pass

            return len(self._documents) > 0

    @property
    def document_count(self) -> int:
        return len(self._documents)
