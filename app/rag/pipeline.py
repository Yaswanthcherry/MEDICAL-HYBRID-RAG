import os
from typing import List, Dict, Any, Optional

from ingestion.document_processor import DocumentProcessor
from vectorstore.vector_store import VectorStore
from retrieval.dense_retriever import DenseRetriever
from retrieval.bm25_retriever import BM25Retriever
from retrieval.hybrid_retriever import HybridRetriever
from rag.prompt import build_prompt


class RAGPipeline:
    """End-to-end Hybrid RAG pipeline.

    Workflow:
      1. Ingest  – chunk documents, build dense index + BM25 index.
      2. Retrieve – fuse dense and BM25 results via RRF (or select single mode).
      3. Augment  – inject retrieved context into a structured prompt.
      4. Generate – send prompt to an LLM and return the answer.
    """

    def __init__(
        self,
        vector_store: Optional[VectorStore] = None,
        llm=None,
        chunk_size: int = 768,
        chunk_overlap: int = 128,
        top_k: int = 5,
        rrf_k: int = 60,
    ):
        self.vector_store = vector_store
        self.llm = llm
        self.top_k = top_k

        self.processor = DocumentProcessor(
            chunk_size=chunk_size, chunk_overlap=chunk_overlap
        )
        self.bm25_retriever = BM25Retriever()
        self.dense_retriever = DenseRetriever(vector_store=self.vector_store)
        self.hybrid_retriever = HybridRetriever(
            dense_retriever=self.dense_retriever,
            bm25_retriever=self.bm25_retriever,
            rrf_k=rrf_k,
        )

    # ── Ingestion ─────────────────────────────────────────────────────────────

    def ingest(self, data_path: str) -> List[Dict[str, Any]]:
        """Process files from *data_path* and index them for retrieval."""
        if os.path.isdir(data_path):
            chunks = self.processor.process_directory(data_path)
        else:
            chunks = self.processor.process_file(data_path)

        if not chunks:
            print(f"No chunks extracted from '{data_path}'.")
            return []

        # Index in VectorStore first so document_count is authoritative
        if self.vector_store is not None:
            if self.vector_store.document_count > 0:
                # Store already has data – append incrementally
                self.vector_store.add_documents(chunks)
            else:
                # Fresh store – build index from scratch
                self.vector_store.build_from_documents(chunks)

            if hasattr(self.vector_store, "persist"):
                try:
                    self.vector_store.persist()
                except Exception as e:
                    print(f"Warning: could not persist vector store: {e}")

        # Rebuild BM25 from the full authoritative document list so it always
        # stays in sync with the vector store, even across restarts where the
        # BM25 index starts empty.
        if self.vector_store is not None and hasattr(self.vector_store, "_documents"):
            all_docs = self.vector_store._documents
        else:
            existing_bm25 = self.bm25_retriever.documents or []
            all_docs = existing_bm25 + chunks
        self.bm25_retriever.index_documents(all_docs)

        print(f"Ingested {len(chunks)} chunks from '{data_path}'.")
        return chunks

    # ── Retrieval ─────────────────────────────────────────────────────────────

    def retrieve(
        self,
        query: str,
        top_k: Optional[int] = None,
        mode: str = "hybrid",
    ) -> List[Dict[str, Any]]:
        """Retrieve relevant document chunks for *query*.
        
        Args:
            query: The search question.
            top_k: Optional override for number of documents.
            mode: 'hybrid', 'dense', or 'sparse'/'bm25'.
        """
        k = top_k if top_k is not None else self.top_k
        mode_lower = mode.lower()

        if mode_lower in ("dense", "semantic"):
            return self.dense_retriever.retrieve(query, top_k=k)
        elif mode_lower in ("sparse", "bm25", "keyword"):
            return self.bm25_retriever.retrieve(query, top_k=k)
        else:
            return self.hybrid_retriever.retrieve(query, top_k=k)

    # ── Generation ────────────────────────────────────────────────────────────

    def generate(self, prompt: str) -> str:
        """Generate an answer using the configured LLM."""
        if self.llm is None:
            return "[LLM not configured] Prompt ready:\n\n" + prompt
        return self.llm.generate(prompt)

    # ── Full pipeline ─────────────────────────────────────────────────────────

    def run(self, query: str, mode: str = "hybrid") -> str:
        """Retrieve -> Prompt -> Generate."""
        docs = self.retrieve(query, mode=mode)
        prompt = build_prompt(query, docs)
        return self.generate(prompt)
