import os
import time
from typing import Any, Dict, List, Optional, Tuple

from ingestion.contextual_chunker import ContextualChunker
from ingestion.document_processor import DocumentProcessor
from ingestion.parent_child_chunker import ParentChildChunker
from ingestion.semantic_chunker import SemanticChunker
from rag.prompt import build_prompt
from retrieval.bm25_retriever import BM25Retriever
from retrieval.dense_retriever import DenseRetriever
from retrieval.hybrid_retriever import HybridRetriever
from retrieval.hyde import HyDERetriever
from retrieval.multi_query import MultiQueryRetriever
from retrieval.query_rewriter import QueryRewriter
from retrieval.reranker import CrossEncoderReranker
from retrieval.retrieval_config import (
    RetrievalConfig,
    normalize_retrieval_mode,
)
from vectorstore.vector_store import VectorStore

VALID_CHUNKING_STRATEGIES = ("fixed", "parent_child", "contextual", "semantic")
NO_RELEVANT_CHUNKS_ABSTENTION = (
    "I don't have enough relevant information in the indexed documents "
    "to answer this question confidently."
)


def _extract_relevance_score(doc: Dict[str, Any], mode: str, reranked: bool) -> Tuple[float, str]:
    """Return a [0, 1] scale-aware relevance score and its scale label for *doc*."""
    if reranked and doc.get("rerank_prob") is not None:
        return float(doc["rerank_prob"]), "rerank_prob"
    if mode == "dense" and doc.get("dense_score") is not None:
        return float(doc["dense_score"]), "dense_cosine_sim"
    if mode == "bm25" and doc.get("bm25_norm_score") is not None:
        return float(doc["bm25_norm_score"]), "bm25_norm"
    if mode == "hybrid_weighted" and doc.get("weighted_score") is not None:
        return float(doc["weighted_score"]), "weighted_norm"
    if doc.get("rrf_norm_score") is not None:
        return float(doc["rrf_norm_score"]), "rrf_norm"
    if doc.get("dense_score") is not None:
        return float(doc["dense_score"]), "dense_cosine_sim"
    if doc.get("bm25_norm_score") is not None:
        return float(doc["bm25_norm_score"]), "bm25_norm"
    return 1.0, "unscored"


class RAGPipeline:
    """End-to-end Hybrid RAG pipeline with Day 4 Chunking & Day 5 Retrieval Tuning.

    Supports 5 retrieval modes:
      - `dense`: Dense vector search (FAISS FlatL2 normalized to [0, 1] cosine similarity)
      - `bm25`: Sparse Okapi BM25 retrieval
      - `hybrid_weighted`: Min-max normalized linear fusion S(d) = alpha*S_dense + (1-alpha)*S_bm25
      - `hybrid_rrf`: Reciprocal Rank Fusion (RRF, k=rrf_k)
      - `hybrid_rrf_rerank`: Hybrid RRF followed by Cross-Encoder reranking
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
        chunking_strategy: str = "fixed",
        retrieval_config: Optional[RetrievalConfig] = None,
    ):
        self.vector_store = vector_store
        self.llm = llm
        self.retrieval_config = retrieval_config or RetrievalConfig(
            final_top_k=top_k,
            rrf_k=rrf_k,
        )
        self.top_k = self.retrieval_config.final_top_k
        self.chunking_strategy = (
            chunking_strategy if chunking_strategy in VALID_CHUNKING_STRATEGIES else "fixed"
        )

        self.processor = DocumentProcessor(
            chunk_size=chunk_size, chunk_overlap=chunk_overlap
        )
        self.parent_child_chunker = ParentChildChunker()
        self.contextual_chunker = ContextualChunker(
            llm=self.llm, chunk_size=chunk_size, chunk_overlap=chunk_overlap
        )
        embed_fn = getattr(self.vector_store, "_embed", None) if self.vector_store else None
        self.semantic_chunker = SemanticChunker(embed_fn=embed_fn)

        self.parent_store: Dict[str, Dict[str, Any]] = {}
        if self.vector_store is not None and hasattr(self.vector_store, "parent_store"):
            self.parent_store = dict(self.vector_store.parent_store)

        self.bm25_retriever = BM25Retriever()
        self.dense_retriever = DenseRetriever(vector_store=self.vector_store)
        self.hybrid_retriever = HybridRetriever(
            dense_retriever=self.dense_retriever,
            bm25_retriever=self.bm25_retriever,
            rrf_k=self.retrieval_config.rrf_k,
        )
        self.reranker = reranker if reranker is not None else CrossEncoderReranker()
        self.query_rewriter = QueryRewriter(llm=self.llm)
        self.multi_query_retriever = MultiQueryRetriever(
            hybrid_retriever=self.hybrid_retriever,
            llm=self.llm,
            reranker=self.reranker,
            rrf_k=self.retrieval_config.rrf_k,
        )
        self.hyde_retriever = HyDERetriever(
            dense_retriever=self.dense_retriever,
            llm=self.llm,
            hybrid_retriever=self.hybrid_retriever,
            rrf_k=self.retrieval_config.rrf_k,
        )
        self.last_trace: Dict[str, Any] = {}

    def _sync_llm(self):
        """Keep sub-components aligned if self.llm is reassigned at runtime."""
        self.query_rewriter.llm = self.llm
        self.multi_query_retriever.llm = self.llm
        self.hyde_retriever.llm = self.llm
        self.contextual_chunker.llm = self.llm
        if self.vector_store is not None and hasattr(self.vector_store, "_embed"):
            self.semantic_chunker._embed_fn = self.vector_store._embed

    def _reset_indices(self):
        """Clear in-memory vector store, parent store, and BM25 indices."""
        self.parent_store = {}
        self.bm25_retriever.index_documents([])
        if self.vector_store is not None:
            self.vector_store._documents = []
            if hasattr(self.vector_store, "_vectors"):
                self.vector_store._vectors = None
            if hasattr(self.vector_store, "_index"):
                self.vector_store._index = None
            if hasattr(self.vector_store, "_parent_store"):
                self.vector_store._parent_store = {}

    # ── Ingestion ─────────────────────────────────────────────────────────────

    def chunk_path(
        self,
        data_path: str,
        chunking_strategy: Optional[str] = None,
    ) -> Tuple[List[Dict[str, Any]], Dict[str, Dict[str, Any]]]:
        """Load and chunk *data_path* according to *chunking_strategy*."""
        self._sync_llm()
        strategy = (chunking_strategy or self.chunking_strategy).lower()
        is_dir = os.path.isdir(data_path)

        if strategy == "parent_child":
            if is_dir:
                return self.parent_child_chunker.process_directory(data_path)
            return self.parent_child_chunker.process_file(data_path)

        if strategy == "contextual":
            chunks = (
                self.contextual_chunker.process_directory(data_path)
                if is_dir
                else self.contextual_chunker.process_file(data_path)
            )
            return chunks, {}

        if strategy == "semantic":
            chunks = (
                self.semantic_chunker.process_directory(data_path)
                if is_dir
                else self.semantic_chunker.process_file(data_path)
            )
            return chunks, {}

        chunks = (
            self.processor.process_directory(data_path)
            if is_dir
            else self.processor.process_file(data_path)
        )
        return chunks, {}

    def ingest_chunks(
        self,
        chunks: List[Dict[str, Any]],
        parent_store: Optional[Dict[str, Dict[str, Any]]] = None,
        reset_index: bool = False,
        persist: bool = True,
    ) -> List[Dict[str, Any]]:
        """Index pre-chunked documents (and optional parent_store) into FAISS & BM25."""
        if reset_index:
            self._reset_indices()

        if not chunks:
            return []

        if parent_store:
            self.parent_store.update(parent_store)
            if self.vector_store is not None and hasattr(self.vector_store, "set_parent_store"):
                self.vector_store.set_parent_store(parent_store)

        if self.vector_store is not None:
            if self.vector_store.document_count > 0:
                self.vector_store.add_documents(chunks)
            else:
                self.vector_store.build_from_documents(chunks)

            if persist and hasattr(self.vector_store, "persist"):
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
        return chunks

    def ingest(
        self,
        data_path: str,
        chunking_strategy: Optional[str] = None,
        reset_index: bool = False,
    ) -> List[Dict[str, Any]]:
        """Process files from *data_path* and index them for retrieval."""
        strategy = (chunking_strategy or self.chunking_strategy).lower()
        if strategy in VALID_CHUNKING_STRATEGIES:
            self.chunking_strategy = strategy

        chunks, parents = self.chunk_path(data_path, chunking_strategy=strategy)
        if not chunks:
            print(f"No chunks extracted from '{data_path}'.")
            return []

        self.ingest_chunks(chunks, parent_store=parents, reset_index=reset_index)
        parent_msg = f" (mapped to {len(parents)} parent chunks)" if parents else ""
        print(f"Ingested {len(chunks)} chunks from '{data_path}' using '{strategy}'{parent_msg}.")
        return chunks

    # ── Retrieval ─────────────────────────────────────────────────────────────

    def _active_parent_store(self) -> Dict[str, Dict[str, Any]]:
        if self.parent_store:
            return self.parent_store
        if self.vector_store is not None and hasattr(self.vector_store, "parent_store"):
            return self.vector_store.parent_store
        return {}

    def retrieve_with_trace(
        self,
        query: str,
        top_k: Optional[int] = None,
        mode: Optional[str] = None,
        use_rewriter: bool = False,
        use_multi_query: bool = False,
        use_reranker: Optional[bool] = None,
        use_hyde: bool = False,
        chunking_strategy: Optional[str] = None,
        config: Optional[RetrievalConfig] = None,
    ) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
        """Retrieve relevant chunks and return (chunks, execution_trace)."""
        self._sync_llm()
        cfg = config or self.retrieval_config

        resolved_mode = normalize_retrieval_mode(mode if mode is not None else cfg.mode)
        k = top_k if top_k is not None else (cfg.final_top_k or self.top_k)

        # Resolve reranking flag: explicit argument overrides config/mode
        if use_reranker is not None:
            should_rerank = bool(use_reranker)
        elif resolved_mode == "hybrid_rrf_rerank":
            should_rerank = bool(cfg.rerank_enabled)
        else:
            should_rerank = False

        dense_k = max(cfg.dense_top_k, k)
        bm25_k = max(cfg.bm25_top_k, k)
        rerank_k = cfg.rerank_top_k if mode is None and top_k is None else k
        if should_rerank and config is not None and top_k is None:
            rerank_k = cfg.rerank_top_k
            k = cfg.rerank_top_k

        self.hybrid_retriever.rrf_k = cfg.rrf_k
        self.multi_query_retriever.rrf_k = cfg.rrf_k
        self.hyde_retriever.rrf_k = cfg.rrf_k

        active_strategy = (chunking_strategy or self.chunking_strategy).lower()
        parent_store = self._active_parent_store()
        has_parents = bool(parent_store) and (
            active_strategy == "parent_child"
            or any("parent_id" in d for d in (self.bm25_retriever.documents or [])[:5])
        )
        retrieve_k = max(k * 3, 12) if has_parents else k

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
            fetch_k = max(dense_k, retrieve_k * 2) if should_rerank else retrieve_k
            candidates, hyde_meta = self.hyde_retriever.retrieve_with_details(
                search_query,
                top_k=fetch_k,
                combine_with_bm25=(resolved_mode != "dense"),
            )
            retrieval_ms = round((time.perf_counter() - t_ret0) * 1000.0, 2)
            hypothetical_passage = hyde_meta.get("hypothetical_passage", "")
            if should_rerank and candidates:
                t_rr0 = time.perf_counter()
                docs = self.reranker.rerank(search_query, candidates, top_k=max(rerank_k, retrieve_k) if has_parents else rerank_k)
                rerank_ms = round((time.perf_counter() - t_rr0) * 1000.0, 2)
            else:
                docs = candidates[:retrieve_k]

        elif use_multi_query:
            docs, mq_meta = self.multi_query_retriever.retrieve_with_details(
                search_query,
                top_k=max(rerank_k, retrieve_k) if has_parents else (rerank_k if should_rerank else retrieve_k),
                use_reranker=should_rerank,
            )
            sub_queries = mq_meta.get("sub_queries", [])
            retrieval_ms = mq_meta.get("retrieval_ms", 0.0)
            rerank_ms = mq_meta.get("rerank_ms", 0.0)

        else:
            t_ret0 = time.perf_counter()
            if resolved_mode == "dense":
                fetch_k = max(dense_k, retrieve_k) if should_rerank else retrieve_k
                candidates = self.dense_retriever.retrieve_with_scores(search_query, top_k=fetch_k)
            elif resolved_mode == "bm25":
                fetch_k = max(bm25_k, retrieve_k) if should_rerank else retrieve_k
                candidates = self.bm25_retriever.retrieve_with_scores(search_query, top_k=fetch_k)
            elif resolved_mode == "hybrid_weighted":
                fetch_k = max(dense_k, bm25_k, retrieve_k) if should_rerank else retrieve_k
                candidates = self.hybrid_retriever.retrieve_weighted(
                    search_query,
                    dense_top_k=max(dense_k, fetch_k),
                    bm25_top_k=max(bm25_k, fetch_k),
                    final_top_k=fetch_k,
                    dense_weight=cfg.dense_weight,
                    bm25_weight=cfg.bm25_weight,
                )
            else:
                # hybrid_rrf or hybrid_rrf_rerank
                pool_k = max(dense_k, bm25_k, retrieve_k) if should_rerank else retrieve_k
                candidates = self.hybrid_retriever.retrieve(
                    search_query,
                    top_k=pool_k,
                    dense_top_k=max(dense_k, pool_k),
                    bm25_top_k=max(bm25_k, pool_k),
                )
            retrieval_ms = round((time.perf_counter() - t_ret0) * 1000.0, 2)

            if should_rerank and candidates:
                t_rr0 = time.perf_counter()
                rr_target = max(rerank_k, retrieve_k) if has_parents else rerank_k
                docs = self.reranker.rerank(search_query, candidates, top_k=rr_target)
                rerank_ms = round((time.perf_counter() - t_rr0) * 1000.0, 2)
            else:
                docs = candidates[:retrieve_k]

        # Map child -> deduplicated parent chunks if parent_child is active
        child_hits_count = len(docs)
        parent_mapped = False
        if has_parents and docs and any("parent_id" in d for d in docs):
            docs = ParentChildChunker.map_children_to_parents(
                docs, parent_store, top_k=k
            )
            parent_mapped = True
        else:
            docs = docs[:k]

        # Attach unified [0, 1] scale-aware relevance score on every chunk
        score_scale = "unscored"
        for d in docs:
            rel_score, scale = _extract_relevance_score(d, resolved_mode, should_rerank)
            d["relevance_score"] = round(rel_score, 5)
            d["relevance_scale"] = scale
            score_scale = scale

        # Minimum relevance threshold filtering
        threshold = cfg.min_relevance_threshold
        chunks_before_filter = len(docs)
        chunks_filtered_count = 0
        if threshold is not None and docs:
            kept = [d for d in docs if d.get("relevance_score", 0.0) >= threshold]
            chunks_filtered_count = chunks_before_filter - len(kept)
            docs = kept

        abstained_no_context = len(docs) == 0

        trace = {
            "original_query": query,
            "rewritten_query": rewritten_query,
            "use_rewriter": use_rewriter,
            "use_multi_query": use_multi_query,
            "use_reranker": should_rerank,
            "use_hyde": use_hyde,
            "mode": resolved_mode,
            "retrieval_config": cfg.to_dict(),
            "chunking_strategy": active_strategy,
            "parent_mapped": parent_mapped,
            "child_hits": child_hits_count if parent_mapped else 0,
            "sub_queries": sub_queries,
            "hypothetical_passage": hypothetical_passage,
            "rewrite_ms": rewrite_ms,
            "retrieval_ms": retrieval_ms,
            "rerank_ms": rerank_ms,
            "score_scale": score_scale,
            "min_relevance_threshold": threshold,
            "chunks_before_filter": chunks_before_filter,
            "chunks_filtered_count": chunks_filtered_count,
            "abstained_no_context": abstained_no_context,
            "num_chunks": len(docs),
        }
        self.last_trace = trace
        return docs, trace

    def retrieve(
        self,
        query: str,
        top_k: Optional[int] = None,
        mode: Optional[str] = None,
        use_rewriter: bool = False,
        use_multi_query: bool = False,
        use_reranker: Optional[bool] = None,
        use_hyde: bool = False,
        chunking_strategy: Optional[str] = None,
        config: Optional[RetrievalConfig] = None,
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
            chunking_strategy=chunking_strategy,
            config=config,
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
        mode: Optional[str] = None,
        use_rewriter: bool = False,
        use_multi_query: bool = False,
        use_reranker: Optional[bool] = None,
        use_hyde: bool = False,
        chunking_strategy: Optional[str] = None,
        config: Optional[RetrievalConfig] = None,
    ) -> str:
        """Optimize -> Retrieve -> Threshold Check -> Prompt -> Generate."""
        docs, _ = self.retrieve_with_trace(
            query=query,
            mode=mode,
            use_rewriter=use_rewriter,
            use_multi_query=use_multi_query,
            use_reranker=use_reranker,
            use_hyde=use_hyde,
            chunking_strategy=chunking_strategy,
            config=config,
        )
        if not docs:
            return NO_RELEVANT_CHUNKS_ABSTENTION
        prompt = build_prompt(query, docs)
        return self.generate(prompt)
