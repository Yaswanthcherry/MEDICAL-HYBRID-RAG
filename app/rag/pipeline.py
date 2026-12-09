import os
import time
from typing import Any, Dict, List, Optional, Tuple

from ingestion.document_processor import DocumentProcessor
from rag.prompt import build_prompt
from retrieval.bm25_retriever import BM25Retriever
from retrieval.dense_retriever import DenseRetriever
from retrieval.hybrid_retriever import HybridRetriever
from retrieval.hyde import HyDERetriever
from retrieval.multi_query import MultiQueryRetriever
from retrieval.query_rewriter import QueryRewriter
from retrieval.reranker import CrossEncoderReranker
from vectorstore.vector_store import VectorStore


class RAGPipeline:
    """End-to-end Hybrid RAG pipeline with Phase 3 query optimization & reranking.

    Workflow:
      1. Ingest   – chunk documents, build dense index + BM25 index.
      2. Optimize – optional Query Rewriter, Multi-Query expansion, or HyDE.
      3. Retrieve – dense, sparse, or RRF-fused hybrid retrieval (+ deduplication).
      4. Rerank   – optional Cross-Encoder reranking of top candidates.
      5. Augment  – inject ONLY real retrieved chunks into a structured prompt.
      6. Generate – send prompt to an LLM and return the answer.
    """

    def __init__(
        self,
        vector_store: Optional[VectorStore] = None,
        llm=None,
        chunk_size: int = 768,
        chunk_overlap: int = 128,
        top_k: int = 5,
        rrf_k: int = 60,
        reranker: Optional[CrossEncoderReranker] = None,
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
        self.reranker = reranker if reranker is not None else CrossEncoderReranker()
        self.query_rewriter = QueryRewriter(llm=self.llm)
        self.multi_query_retriever = MultiQueryRetriever(
            hybrid_retriever=self.hybrid_retriever,
            llm=self.llm,
            reranker=self.reranker,
            rrf_k=rrf_k,
        )
        self.hyde_retriever = HyDERetriever(
            dense_retriever=self.dense_retriever,
            llm=self.llm,
            hybrid_retriever=self.hybrid_retriever,
            rrf_k=rrf_k,
        )
        self.last_trace: Dict[str, Any] = {}

    def _sync_llm(self):
        """Keep sub-components aligned if self.llm is reassigned at runtime."""
        self.query_rewriter.llm = self.llm
        self.multi_query_retriever.llm = self.llm
        self.hyde_retriever.llm = self.llm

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

        if self.vector_store is not None:
            if self.vector_store.document_count > 0:
                self.vector_store.add_documents(chunks)
            else:
                self.vector_store.build_from_documents(chunks)

            if hasattr(self.vector_store, "persist"):
                try:
                    self.vector_store.persist()
                except Exception as e:
                    print(f"Warning: could not persist vector store: {e}")

        if self.vector_store is not None and hasattr(self.vector_store, "_documents"):
            all_docs = self.vector_store._documents
        else:
            existing_bm25 = self.bm25_retriever.documents or []
            all_docs = existing_bm25 + chunks
        self.bm25_retriever.index_documents(all_docs)

        print(f"Ingested {len(chunks)} chunks from '{data_path}'.")
        return chunks

    # ── Retrieval ─────────────────────────────────────────────────────────────

    def retrieve_with_trace(
        self,
        query: str,
        top_k: Optional[int] = None,
        mode: str = "hybrid",
        use_rewriter: bool = False,
        use_multi_query: bool = False,
        use_reranker: bool = False,
        use_hyde: bool = False,
    ) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
        """Retrieve relevant chunks and return (chunks, execution_trace)."""
        self._sync_llm()
        k = top_k if top_k is not None else self.top_k
        mode_lower = mode.lower()

        rewrite_ms = 0.0
        rewritten_query = query
        if use_rewriter:
            t_rw0 = time.perf_counter()
            rw_result = self.query_rewriter.rewrite(query)
            rewrite_ms = round((time.perf_counter() - t_rw0) * 1000.0, 2)
            rewritten_query = rw_result.get("rewritten_query", query)

        search_query = rewritten_query
        sub_queries: List[str] = []
        hypothetical_passage = ""
        retrieval_ms = 0.0
        rerank_ms = 0.0

        if use_hyde:
            t_ret0 = time.perf_counter()
            fetch_k = max(k * 3, 15) if use_reranker else k
            candidates, hyde_meta = self.hyde_retriever.retrieve_with_details(
                search_query,
                top_k=fetch_k,
                combine_with_bm25=(mode_lower == "hybrid"),
            )
            retrieval_ms = round((time.perf_counter() - t_ret0) * 1000.0, 2)
            hypothetical_passage = hyde_meta.get("hypothetical_passage", "")
            if use_reranker and candidates:
                t_rr0 = time.perf_counter()
                docs = self.reranker.rerank(search_query, candidates, top_k=k)
                rerank_ms = round((time.perf_counter() - t_rr0) * 1000.0, 2)
            else:
                docs = candidates[:k]

        elif use_multi_query:
            docs, mq_meta = self.multi_query_retriever.retrieve_with_details(
                search_query,
                top_k=k,
                use_reranker=use_reranker,
            )
            sub_queries = mq_meta.get("sub_queries", [])
            retrieval_ms = mq_meta.get("retrieval_ms", 0.0)
            rerank_ms = mq_meta.get("rerank_ms", 0.0)

        else:
            t_ret0 = time.perf_counter()
            fetch_k = max(k * 3, 15) if use_reranker else k
            if mode_lower in ("dense", "semantic"):
                candidates = self.dense_retriever.retrieve(search_query, top_k=fetch_k)
            elif mode_lower in ("sparse", "bm25", "keyword"):
                candidates = self.bm25_retriever.retrieve(search_query, top_k=fetch_k)
            else:
                candidates = self.hybrid_retriever.retrieve(search_query, top_k=fetch_k)
            retrieval_ms = round((time.perf_counter() - t_ret0) * 1000.0, 2)

            if use_reranker and candidates:
                t_rr0 = time.perf_counter()
                docs = self.reranker.rerank(search_query, candidates, top_k=k)
                rerank_ms = round((time.perf_counter() - t_rr0) * 1000.0, 2)
            else:
                docs = candidates[:k]

        trace = {
            "original_query": query,
            "rewritten_query": rewritten_query,
            "use_rewriter": use_rewriter,
            "use_multi_query": use_multi_query,
            "use_reranker": use_reranker,
            "use_hyde": use_hyde,
            "mode": mode_lower,
            "sub_queries": sub_queries,
            "hypothetical_passage": hypothetical_passage,
            "rewrite_ms": rewrite_ms,
            "retrieval_ms": retrieval_ms,
            "rerank_ms": rerank_ms,
            "num_chunks": len(docs),
        }
        self.last_trace = trace
        return docs, trace

    def retrieve(
        self,
        query: str,
        top_k: Optional[int] = None,
        mode: str = "hybrid",
        use_rewriter: bool = False,
        use_multi_query: bool = False,
        use_reranker: bool = False,
        use_hyde: bool = False,
    ) -> List[Dict[str, Any]]:
        """Retrieve relevant document chunks for *query*."""
        docs, _ = self.retrieve_with_trace(
            query=query,
            top_k=top_k,
            mode=mode,
            use_rewriter=use_rewriter,
            use_multi_query=use_multi_query,
            use_reranker=use_reranker,
            use_hyde=use_hyde,
        )
        return docs

    # ── Generation ────────────────────────────────────────────────────────────

    def generate(self, prompt: str) -> str:
        """Generate an answer using the configured LLM."""
        if self.llm is None:
            return "[LLM not configured] Prompt ready:\n\n" + prompt
        return self.llm.generate(prompt)

    # ── Full pipeline ─────────────────────────────────────────────────────────

    def run(
        self,
        query: str,
        mode: str = "hybrid",
        use_rewriter: bool = False,
        use_multi_query: bool = False,
        use_reranker: bool = False,
        use_hyde: bool = False,
    ) -> str:
        """Optimize -> Retrieve -> Prompt (real chunks only) -> Generate."""
        docs, _ = self.retrieve_with_trace(
            query=query,
            mode=mode,
            use_rewriter=use_rewriter,
            use_multi_query=use_multi_query,
            use_reranker=use_reranker,
            use_hyde=use_hyde,
        )
        # Safety: build_prompt always receives the user's query and ONLY real retrieved chunks
        prompt = build_prompt(query, docs)
        return self.generate(prompt)
