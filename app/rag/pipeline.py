import hashlib
import os
import threading
import time
from typing import Any, Dict, List, Optional, Tuple

from agent.rag_agent import MedicalRAGAgent
from cache.semantic_cache import SemanticCache, compute_corpus_fingerprint
from graph.graph_retriever import GraphRetriever, HybridGraphRetriever
from ingestion.contextual_chunker import ContextualChunker
from ingestion.document_processor import DocumentProcessor
from ingestion.parent_child_chunker import ParentChildChunker
from ingestion.semantic_chunker import SemanticChunker
from memory.conversation_memory import ThreadConversationMemory
from monitoring.rag_logger import RAGObservabilityLogger
from observability import MetricsAggregator, PROMPT_VERSION, RequestTracer, estimate_cost_usd
from orchestration.structured_output import build_abstention_structured_output
from orchestration.workflow import MultiAgentMedicalRAG
from llm.groq_llm import InferenceConfig, inference_profile_for_tier
from rag.prompt import build_messages, select_context_chunks
from security.adversarial_guard import AdversarialGuard, check_output_safety, sanitize_retrieved_documents
from retrieval.adaptive_retriever import AdaptiveRetriever
from retrieval.bm25_retriever import BM25Retriever
from retrieval.dense_retriever import DenseRetriever
from retrieval.hybrid_retriever import HybridRetriever
from retrieval.hyde import HyDERetriever
from retrieval.multi_query import MultiQueryRetriever
from retrieval.query_rewriter import QueryRewriter
from retrieval.reranker import CrossEncoderReranker, MetadataAwareReranker
from retrieval.retrieval_config import RetrievalConfig, normalize_retrieval_mode
from services.reliability import (
    build_degraded_response,
    retry_with_backoff,
    run_with_timeout,
    validate_query,
    validate_retrieval_params,
)
from vectorstore.vector_store import VectorStore

def compute_chunk_content_hash(doc: Dict[str, Any]) -> str:
    """Compute a deterministic SHA-256 content hash for incremental ingestion dedup."""
    doc_id = str(doc.get("document_id") or doc.get("patient_id") or "").strip().upper()
    section = str(doc.get("section") or "").strip()
    orig = str(doc.get("original_text") or doc.get("text") or "").strip()
    enr = str(doc.get("enriched_text") or "").strip()
    blob = f"{doc_id}|{section}|{orig}|{enr}"
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()[:24]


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
    """End-to-end Hybrid RAG pipeline with Day 4 Chunking, Day 5 Tuning & Day 7 Production Controls."""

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
        cache: Optional[SemanticCache] = None,
        logger: Optional[RAGObservabilityLogger] = None,
        tracer: Optional[RequestTracer] = None,
        llm_timeout_s: Optional[float] = 45.0,
        max_llm_retries: int = 2,
        graph_retriever: Optional[GraphRetriever] = None,
        use_graph_rag: bool = False,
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
        self.llm_timeout_s = llm_timeout_s
        self.max_llm_retries = max_llm_retries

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

        self.cache = cache
        if self.cache is not None and getattr(self.cache, "_embed_fn", None) is None and embed_fn is not None:
            self.cache._embed_fn = embed_fn
        self.logger = logger
        self.tracer = tracer or RequestTracer()
        self.metrics = MetricsAggregator(self.tracer)
        self._index_lock = threading.RLock()
        self._token_tls = threading.local()
        self.last_trace: Dict[str, Any] = {}
        self.last_ingest_stats: Dict[str, int] = {
            "chunks_submitted": 0,
            "chunks_added": 0,
            "skipped_unchanged": 0,
        }
        self.graph_retriever = graph_retriever or GraphRetriever()
        self.hybrid_graph_retriever = HybridGraphRetriever(self.graph_retriever)
        self.default_use_graph_rag = bool(use_graph_rag)
        self.security_guard = AdversarialGuard()
        self.memory = ThreadConversationMemory()
        self.adaptive_retriever = AdaptiveRetriever(pipeline=self)
        self.agent = MedicalRAGAgent(pipeline=self)
        self.multi_agent = MultiAgentMedicalRAG(pipeline=self, memory=self.memory)

    def _record_day19_trace(
        self,
        *,
        query: str,
        trace: Dict[str, Any],
        total_ms: float,
        status: str,
        error_type: Optional[str] = None,
        structured_output: Optional[Dict[str, Any]] = None,
        patient_ids: Optional[List[str]] = None,
        thread_id: str = "default",
        cache_hit: bool = False,
        docs_count: int = 0,
        conflicts_count: int = 0,
        hitl_paused: bool = False,
        ttft_ms: Optional[float] = None,
        tokens_per_sec: Optional[float] = None,
        model_tier: Optional[str] = None,
        fallback_used: bool = False,
    ) -> Dict[str, Any]:
        """Emit Day 19 PHI-safe spans & request summary and enrich `trace` metadata."""
        import uuid

        trace_id = (
            uuid.uuid4().hex[:12]
            if cache_hit
            else (trace.get("correlation_id") or uuid.uuid4().hex[:12])
        )
        model_name = "cache" if cache_hit else str(getattr(self.llm, "model", None) or "none")
        if cache_hit:
            in_tok = 0
            out_tok = 0
            tok_info = {"input_tokens": 0, "output_tokens": 0, "total_tokens": 0}
            spans = {
                "query_rewrite": 0.0,
                "hybrid_retrieval": 0.0,
                "reranking": 0.0,
                "llm_generation": 0.0,
                "output_validation": 0.0,
                "hitl_pause": 0.0,
            }
            cost_usd = 0.0
        else:
            tok_info = dict(trace.get("token_usage") or {})
            if not tok_info:
                acc = self._consume_token_usage()
                last_u = getattr(self.llm, "last_usage", None) or {}
                in_t = int(acc.get("input_tokens") or last_u.get("prompt_tokens") or 0)
                out_t = int(acc.get("output_tokens") or last_u.get("completion_tokens") or 0)
                tot_t = int(acc.get("total_tokens") or last_u.get("total_tokens") or (in_t + out_t))
                tok_info = {"input_tokens": in_t, "output_tokens": out_t, "total_tokens": tot_t}
            in_tok = int(tok_info.get("input_tokens") or 0)
            out_tok = int(tok_info.get("output_tokens") or 0)

            spans = dict(trace.get("span_timings_ms") or {})
            if not spans:
                spans = {
                    "query_rewrite": round(float(trace.get("rewrite_ms", trace.get("routing_ms", 0.0))), 2),
                    "hybrid_retrieval": round(float(trace.get("retrieval_ms", 0.0)), 2),
                    "reranking": round(float(trace.get("rerank_ms", 0.0)), 2),
                    "llm_generation": round(float(trace.get("llm_ms", 0.0)), 2),
                    "output_validation": round(float(trace.get("evaluation_ms", 0.0)), 2),
                    "hitl_pause": 0.0,
                }

            cost_usd = estimate_cost_usd(model_name, in_tok, out_tok)

        parse_mode = (structured_output or {}).get("parse_mode")
        if not cache_hit and self.llm is None and parse_mode == "deterministic_fallback":
            status = "degraded"
            error_type = error_type or "LLMUnavailableFallback"

        for s_name, s_ms in spans.items():
            if s_ms > 0.0 or (s_name == "hitl_pause" and hitl_paused):
                self.tracer.emit_span(
                    request_id=trace_id,
                    span_name=s_name,
                    duration_ms=s_ms,
                    thread_id=thread_id,
                    model=model_name,
                    prompt_version=PROMPT_VERSION,
                    input_tokens=in_tok if s_name == "llm_generation" else 0,
                    output_tokens=out_tok if s_name == "llm_generation" else 0,
                    status=status,
                    error_type=error_type,
                    patient_ids=patient_ids,
                )

        self.tracer.emit_request_trace(
            request_id=trace_id,
            query=query,
            thread_id=thread_id,
            model=model_name,
            prompt_version=PROMPT_VERSION,
            span_timings_ms=spans,
            total_ms=total_ms,
            input_tokens=in_tok,
            output_tokens=out_tok,
            status=status,
            error_type=error_type,
            parse_mode=parse_mode,
            patient_ids=patient_ids,
            cache_hit=cache_hit,
            chunks_count=docs_count,
            conflicts_count=conflicts_count,
            hitl_paused=hitl_paused,
            ttft_ms=ttft_ms,
            tokens_per_sec=tokens_per_sec,
            model_tier=model_tier or trace.get("model_tier"),
            fallback_used=fallback_used or bool(getattr(self.llm, "last_fallback_used", False)),
        )

        trace["trace_id"] = trace_id
        trace["prompt_version"] = PROMPT_VERSION
        trace["model"] = model_name
        trace["span_timings_ms"] = spans
        trace["token_usage"] = tok_info
        trace["estimated_cost_usd"] = cost_usd
        return {
            "trace_id": trace_id,
            "prompt_version": PROMPT_VERSION,
            "span_timings_ms": spans,
            "token_usage": tok_info,
            "estimated_cost_usd": cost_usd,
        }

    def _sync_llm(self):
        """Keep sub-components aligned if self.llm or vector_store is reassigned at runtime."""
        self.query_rewriter.llm = self.llm
        self.multi_query_retriever.llm = self.llm
        self.hyde_retriever.llm = self.llm
        self.contextual_chunker.llm = self.llm
        if self.vector_store is not None and hasattr(self.vector_store, "_embed"):
            self.semantic_chunker._embed_fn = self.vector_store._embed
            if self.cache is not None and getattr(self.cache, "_embed_fn", None) is None:
                self.cache._embed_fn = self.vector_store._embed

    def get_corpus_fingerprint(
        self,
        chunking_strategy: Optional[str] = None,
        config: Optional[RetrievalConfig] = None,
        authorized_patient_ids: Optional[List[str]] = None,
    ) -> str:
        docs = getattr(self.vector_store, "_documents", []) if self.vector_store else []
        cfg = (config or self.retrieval_config).to_dict()
        return compute_corpus_fingerprint(
            docs,
            chunking_strategy=(chunking_strategy or self.chunking_strategy),
            retrieval_config=cfg,
            authorized_patient_ids=authorized_patient_ids,
        )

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
        batch_size: int = 32,
    ) -> List[Dict[str, Any]]:
        """Index pre-chunked documents (and optional parent_store) with incremental dedup."""
        with self._index_lock:
            if reset_index:
                self._reset_indices()

            if not chunks:
                self.last_ingest_stats = {"chunks_submitted": 0, "chunks_added": 0, "skipped_unchanged": 0}
                return []

            existing_hashes = set()
            if not reset_index and self.vector_store is not None and hasattr(self.vector_store, "_documents"):
                for existing in self.vector_store._documents:
                    existing_hashes.add(
                        existing.get("content_hash") or compute_chunk_content_hash(existing)
                    )

            deduped_chunks: List[Dict[str, Any]] = []
            for raw_chunk in chunks:
                c = dict(raw_chunk)
                ch = c.get("content_hash") or compute_chunk_content_hash(c)
                c["content_hash"] = ch
                if ch in existing_hashes:
                    continue
                existing_hashes.add(ch)
                deduped_chunks.append(c)

            self.last_ingest_stats = {
                "chunks_submitted": len(chunks),
                "chunks_added": len(deduped_chunks),
                "skipped_unchanged": len(chunks) - len(deduped_chunks),
            }

            if not deduped_chunks:
                # Zero corpus mutation -> skip re-embedding and preserve warm semantic cache
                return []

            if parent_store:
                self.parent_store.update(parent_store)
                if self.vector_store is not None and hasattr(self.vector_store, "set_parent_store"):
                    self.vector_store.set_parent_store(parent_store)

            if self.vector_store is not None:
                if self.vector_store.document_count > 0:
                    try:
                        self.vector_store.add_documents(deduped_chunks, batch_size=batch_size)
                    except TypeError:
                        self.vector_store.add_documents(deduped_chunks)
                else:
                    try:
                        self.vector_store.build_from_documents(deduped_chunks, batch_size=batch_size)
                    except TypeError:
                        self.vector_store.build_from_documents(deduped_chunks)

                if persist and hasattr(self.vector_store, "persist"):
                    try:
                        self.vector_store.persist()
                    except Exception as e:
                        print(f"Warning: could not persist vector store: {e}")

            if self.vector_store is not None and hasattr(self.vector_store, "_documents"):
                all_docs = self.vector_store._documents
            else:
                existing_bm25 = self.bm25_retriever.documents or []
                all_docs = existing_bm25 + deduped_chunks
            self.bm25_retriever.index_documents(all_docs)

            # Invalidate cache only when corpus state actually mutated
            if self.cache is not None:
                self.cache.invalidate_corpus(None)

            return deduped_chunks

    def ingest(
        self,
        data_path: str,
        chunking_strategy: Optional[str] = None,
        reset_index: bool = False,
        batch_size: int = 32,
    ) -> List[Dict[str, Any]]:
        """Process files from *data_path* and index them for retrieval."""
        strategy = (chunking_strategy or self.chunking_strategy).lower()
        if strategy in VALID_CHUNKING_STRATEGIES:
            self.chunking_strategy = strategy

        chunks, parents = self.chunk_path(data_path, chunking_strategy=strategy)
        if not chunks:
            print(f"No chunks extracted from '{data_path}'.")
            return []

        self.ingest_chunks(
            chunks,
            parent_store=parents,
            reset_index=reset_index,
            batch_size=batch_size,
        )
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
        use_graph_rag: Optional[bool] = None,
        metadata_filter: Optional[Dict[str, Any]] = None,
    ) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
        """Retrieve relevant chunks and return (chunks, execution_trace)."""
        self._sync_llm()
        query = validate_query(query)
        cfg = config or self.retrieval_config
        validate_retrieval_params(
            mode=mode if mode is not None else cfg.mode,
            top_k=top_k if top_k is not None else cfg.final_top_k,
            min_relevance_threshold=cfg.min_relevance_threshold,
        )

        resolved_mode = normalize_retrieval_mode(mode if mode is not None else cfg.mode)
        k = top_k if top_k is not None else (cfg.final_top_k or self.top_k)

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

        active_reranker = (
            MetadataAwareReranker()
            if getattr(cfg, "rerank_strategy", "cross_encoder") == "metadata_aware"
            else self.reranker
        )
        rr_batch_size = int(getattr(cfg, "rerank_batch_size", 16))

        with self._index_lock:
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
                    docs = active_reranker.rerank(
                        search_query,
                        candidates,
                        top_k=max(rerank_k, retrieve_k) if has_parents else rerank_k,
                        batch_size=rr_batch_size,
                    )
                    rerank_ms = round((time.perf_counter() - t_rr0) * 1000.0, 2)
                else:
                    docs = candidates[:retrieve_k]

            elif use_multi_query:
                docs, mq_meta = self.multi_query_retriever.retrieve_with_details(
                    search_query,
                    top_k=max(rerank_k, retrieve_k)
                    if has_parents
                    else (rerank_k if should_rerank else retrieve_k),
                    use_reranker=should_rerank,
                )
                sub_queries = mq_meta.get("sub_queries", [])
                retrieval_ms = mq_meta.get("retrieval_ms", 0.0)
                rerank_ms = mq_meta.get("rerank_ms", 0.0)

            else:
                t_ret0 = time.perf_counter()
                if resolved_mode == "dense":
                    fetch_k = max(dense_k, retrieve_k) if should_rerank else retrieve_k
                    if metadata_filter is not None:
                        try:
                            candidates = self.dense_retriever.retrieve_with_scores(
                                search_query, top_k=fetch_k, metadata_filter=metadata_filter
                            )
                        except TypeError:
                            candidates = self.dense_retriever.retrieve_with_scores(search_query, top_k=fetch_k)
                    else:
                        candidates = self.dense_retriever.retrieve_with_scores(search_query, top_k=fetch_k)
                elif resolved_mode == "bm25":
                    fetch_k = max(bm25_k, retrieve_k) if should_rerank else retrieve_k
                    if metadata_filter is not None:
                        try:
                            candidates = self.bm25_retriever.retrieve_with_scores(
                                search_query, top_k=fetch_k, metadata_filter=metadata_filter
                            )
                        except TypeError:
                            candidates = self.bm25_retriever.retrieve_with_scores(search_query, top_k=fetch_k)
                    else:
                        candidates = self.bm25_retriever.retrieve_with_scores(search_query, top_k=fetch_k)
                elif resolved_mode == "hybrid_weighted":
                    fetch_k = max(dense_k, bm25_k, retrieve_k) if should_rerank else retrieve_k
                    if metadata_filter is not None:
                        try:
                            candidates = self.hybrid_retriever.retrieve_weighted(
                                search_query,
                                dense_top_k=max(dense_k, fetch_k),
                                bm25_top_k=max(bm25_k, fetch_k),
                                final_top_k=fetch_k,
                                dense_weight=cfg.dense_weight,
                                bm25_weight=cfg.bm25_weight,
                                metadata_filter=metadata_filter,
                            )
                        except TypeError:
                            candidates = self.hybrid_retriever.retrieve_weighted(
                                search_query,
                                dense_top_k=max(dense_k, fetch_k),
                                bm25_top_k=max(bm25_k, fetch_k),
                                final_top_k=fetch_k,
                                dense_weight=cfg.dense_weight,
                                bm25_weight=cfg.bm25_weight,
                            )
                    else:
                        candidates = self.hybrid_retriever.retrieve_weighted(
                            search_query,
                            dense_top_k=max(dense_k, fetch_k),
                            bm25_top_k=max(bm25_k, fetch_k),
                            final_top_k=fetch_k,
                            dense_weight=cfg.dense_weight,
                            bm25_weight=cfg.bm25_weight,
                        )
                else:
                    pool_k = max(dense_k, bm25_k, retrieve_k) if should_rerank else retrieve_k
                    if metadata_filter is not None:
                        try:
                            candidates = self.hybrid_retriever.retrieve(
                                search_query,
                                top_k=pool_k,
                                dense_top_k=max(dense_k, pool_k),
                                bm25_top_k=max(bm25_k, pool_k),
                                metadata_filter=metadata_filter,
                            )
                        except TypeError:
                            candidates = self.hybrid_retriever.retrieve(
                                search_query,
                                top_k=pool_k,
                                dense_top_k=max(dense_k, pool_k),
                                bm25_top_k=max(bm25_k, pool_k),
                            )
                    else:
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
                    docs = active_reranker.rerank(
                        search_query, candidates, top_k=rr_target, batch_size=rr_batch_size
                    )
                    rerank_ms = round((time.perf_counter() - t_rr0) * 1000.0, 2)
                else:
                    docs = candidates[:retrieve_k]

        child_hits_count = len(docs)
        parent_mapped = False
        if has_parents and docs and any("parent_id" in d for d in docs):
            docs = ParentChildChunker.map_children_to_parents(
                docs, parent_store, top_k=k
            )
            parent_mapped = True
        else:
            docs = docs[:k]

        score_scale = "unscored"
        for d in docs:
            rel_score, scale = _extract_relevance_score(d, resolved_mode, should_rerank)
            d["relevance_score"] = round(rel_score, 5)
            d["relevance_scale"] = scale
            score_scale = scale

        threshold = cfg.min_relevance_threshold
        chunks_before_filter = len(docs)
        chunks_filtered_count = 0
        if threshold is not None and docs:
            kept = [d for d in docs if d.get("relevance_score", 0.0) >= threshold]
            chunks_filtered_count = chunks_before_filter - len(kept)
            docs = kept

        abstained_no_context = len(docs) == 0

        graph_enabled = self.default_use_graph_rag if use_graph_rag is None else bool(use_graph_rag)
        graph_meta: Dict[str, Any] = {
            "graph_triggered": False,
            "graph_backend": None,
            "graph_facts": [],
            "graph_triples": [],
            "graph_cypher_count": 0,
            "graph_cypher_queries": [],
            "graph_ms": 0.0,
        }
        if graph_enabled and not abstained_no_context:
            docs, graph_meta = self.hybrid_graph_retriever.merge_results(
                query=query,
                vector_chunks=docs,
                max_total_chunks=k + 1,
            )

        trace = {
            "original_query": query,
            "rewritten_query": rewritten_query,
            "use_rewriter": use_rewriter,
            "use_multi_query": use_multi_query,
            "use_reranker": should_rerank,
            "use_hyde": use_hyde,
            "use_graph_rag": graph_enabled,
            "graph_triggered": graph_meta["graph_triggered"],
            "graph_backend": graph_meta["graph_backend"],
            "graph_facts": graph_meta["graph_facts"],
            "graph_triples": graph_meta["graph_triples"],
            "graph_cypher_count": graph_meta["graph_cypher_count"],
            "graph_ms": graph_meta["graph_ms"],
            "mode": resolved_mode,
            "retrieval_config": cfg.to_dict(),
            "metadata_filter": metadata_filter,
            "rerank_strategy": getattr(cfg, "rerank_strategy", "cross_encoder"),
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
        use_graph_rag: Optional[bool] = None,
        metadata_filter: Optional[Dict[str, Any]] = None,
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
            use_graph_rag=use_graph_rag,
            metadata_filter=metadata_filter,
        )
        return docs

    # ── Generation & Multi-Call Token Tracking ────────────────────────────────

    def _begin_token_tracking(self) -> None:
        self._token_tls.usage = {"input_tokens": 0, "output_tokens": 0, "total_tokens": 0}

    def _record_llm_usage(self, prompt_text: str, output_text: str) -> None:
        usage = getattr(self.llm, "last_usage", None) or {}
        in_t = int(usage.get("prompt_tokens") or (max(1, len(prompt_text) // 4) if prompt_text else 0))
        out_t = int(usage.get("completion_tokens") or (max(1, len(output_text) // 4) if output_text else 0))
        tot_t = int(usage.get("total_tokens") or (in_t + out_t))
        cur = getattr(self._token_tls, "usage", None)
        if isinstance(cur, dict):
            cur["input_tokens"] += in_t
            cur["output_tokens"] += out_t
            cur["total_tokens"] += tot_t

    def _consume_token_usage(self) -> Dict[str, int]:
        cur = getattr(self._token_tls, "usage", None)
        if isinstance(cur, dict):
            res = dict(cur)
            self._token_tls.usage = None
            return res
        return {}

    def generate(
        self,
        prompt: str,
        *,
        inference_config: Optional[InferenceConfig] = None,
        **overrides: Any,
    ) -> str:
        """Generate an answer using the configured LLM with retry, timeout, and inference controls."""
        if self.llm is None:
            return "[LLM not configured] Prompt ready:\n\n" + prompt

        def _call():
            if inference_config is not None or overrides:
                try:
                    return run_with_timeout(
                        self.llm.generate,
                        self.llm_timeout_s,
                        prompt,
                        inference_config=inference_config,
                        **overrides,
                    )
                except TypeError:
                    full_prompt = (
                        f"{inference_config.system_prompt}\n\n{prompt}"
                        if (inference_config and inference_config.system_prompt)
                        else prompt
                    )
                    return run_with_timeout(self.llm.generate, self.llm_timeout_s, full_prompt)
            return run_with_timeout(self.llm.generate, self.llm_timeout_s, prompt)

        out = retry_with_backoff(_call, max_retries=self.max_llm_retries)
        self._record_llm_usage(prompt, out)
        return out

    def stream_query_events(
        self,
        query: str,
        *,
        mode: Optional[str] = None,
        top_k: Optional[int] = None,
        use_rewriter: bool = False,
        use_multi_query: bool = False,
        use_reranker: Optional[bool] = None,
        use_hyde: bool = False,
        chunking_strategy: Optional[str] = None,
        config: Optional[RetrievalConfig] = None,
        authorized_patient_ids: Optional[List[str]] = None,
        patient_id: Optional[str] = None,
        thread_id: str = "default",
        inference_tier: str = "synthesis",
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
        seed: Optional[int] = None,
        use_cache: bool = True,
    ):
        """Yield structured `(event_name, payload)` streaming events with TTFT & TPS telemetry."""
        t_start = time.perf_counter()
        self._begin_token_tracking()
        cleaned_query = validate_query(query)
        cfg = config or self.retrieval_config
        resolved_mode = normalize_retrieval_mode(mode if mode is not None else cfg.mode)
        active_strategy = (chunking_strategy or self.chunking_strategy).lower()

        sec_decision = self.security_guard.inspect_query(
            cleaned_query,
            authorized_patient_ids=authorized_patient_ids,
            explicit_patient_id=patient_id,
        )
        if sec_decision.blocked:
            total_ms = round((time.perf_counter() - t_start) * 1000.0, 2)
            ops_meta = self._record_day19_trace(
                query=cleaned_query,
                trace={"mode": "security_guardrail", "model_tier": inference_tier},
                total_ms=total_ms,
                status="security_blocked",
                error_type=sec_decision.risk_category,
                patient_ids=sec_decision.requested_patient_ids,
                thread_id=thread_id,
                docs_count=0,
            )
            yield "metadata", {
                "trace_id": ops_meta["trace_id"],
                "blocked": True,
                "risk_category": sec_decision.risk_category,
                "citations": [],
            }
            yield "token", {"delta": sec_decision.reason}
            yield "done", {
                "trace_id": ops_meta["trace_id"],
                "status": "security_blocked",
                "ttft_ms": total_ms,
                "tokens_per_sec": 0.0,
                "total_ms": total_ms,
                "estimated_cost_usd": ops_meta["estimated_cost_usd"],
            }
            return

        effective_filter: Optional[Dict[str, Any]] = None
        if patient_id or authorized_patient_ids is not None:
            effective_filter = {}
            if patient_id:
                effective_filter["patient_id"] = patient_id
            if authorized_patient_ids is not None:
                effective_filter["authorized_patient_ids"] = list(authorized_patient_ids)

        effective_cfg = RetrievalConfig(
            mode=resolved_mode,  # type: ignore[arg-type]
            dense_top_k=cfg.dense_top_k,
            bm25_top_k=cfg.bm25_top_k,
            final_top_k=top_k if top_k is not None else cfg.final_top_k,
            dense_weight=cfg.dense_weight,
            bm25_weight=cfg.bm25_weight,
            rrf_k=cfg.rrf_k,
            min_relevance_threshold=cfg.min_relevance_threshold,
            rerank_enabled=(
                use_reranker
                if use_reranker is not None
                else (cfg.rerank_enabled if resolved_mode == "hybrid_rrf_rerank" else False)
            ),
            rerank_top_k=top_k if top_k is not None else cfg.rerank_top_k,
            rerank_strategy=getattr(cfg, "rerank_strategy", "cross_encoder"),
            rerank_batch_size=getattr(cfg, "rerank_batch_size", 16),
            max_context_chars=getattr(cfg, "max_context_chars", None),
            context_score_dropoff=getattr(cfg, "context_score_dropoff", None),
        )
        fp = self.get_corpus_fingerprint(
            chunking_strategy=active_strategy,
            config=effective_cfg,
            authorized_patient_ids=authorized_patient_ids,
        )

        if use_cache and self.cache is not None:
            cached = self.cache.get(
                cleaned_query,
                corpus_fingerprint=fp,
                authorized_patient_ids=authorized_patient_ids,
            )
            if cached is not None:
                ans = cached.get("answer", "")
                cits = [
                    {"document_id": d.get("document_id"), "section": d.get("section")}
                    for d in cached.get("sources", [])
                ]
                total_ms = round((time.perf_counter() - t_start) * 1000.0, 2)
                ops_meta = self._record_day19_trace(
                    query=cleaned_query,
                    trace={"model_tier": inference_tier},
                    total_ms=total_ms,
                    status="ok",
                    thread_id=thread_id,
                    cache_hit=True,
                    docs_count=len(cits),
                    ttft_ms=total_ms,
                    tokens_per_sec=0.0,
                )
                yield "metadata", {
                    "trace_id": ops_meta["trace_id"],
                    "cache_hit": True,
                    "citations": cits,
                    "model_tier": inference_tier,
                }
                if ans:
                    yield "token", {"delta": ans}
                yield "done", {
                    "trace_id": ops_meta["trace_id"],
                    "status": "ok",
                    "cache_hit": True,
                    "ttft_ms": total_ms,
                    "tokens_per_sec": 0.0,
                    "total_ms": total_ms,
                    "estimated_cost_usd": 0.0,
                }
                return

        docs, trace = self.retrieve_with_trace(
            query=cleaned_query,
            top_k=top_k,
            mode=mode,
            use_rewriter=use_rewriter,
            use_multi_query=use_multi_query,
            use_reranker=use_reranker,
            use_hyde=use_hyde,
            chunking_strategy=active_strategy,
            config=effective_cfg,
            use_graph_rag=False,
            metadata_filter=effective_filter,
        )
        docs, _ = select_context_chunks(
            docs,
            max_context_chars=effective_cfg.max_context_chars,
            min_score=effective_cfg.min_relevance_threshold,
            score_dropoff=effective_cfg.context_score_dropoff,
        )
        docs, _ = sanitize_retrieved_documents(docs)
        cits = [
            {"chunk_id": d.get("chunk_id"), "document_id": d.get("document_id"), "section": d.get("section")}
            for d in docs
        ]
        yield "metadata", {
            "cache_hit": False,
            "chunks_count": len(docs),
            "citations": cits,
            "model_tier": inference_tier,
        }

        if not docs or self.llm is None:
            fallback_msg = NO_RELEVANT_CHUNKS_ABSTENTION if not docs else "[LLM not configured]"
            total_ms = round((time.perf_counter() - t_start) * 1000.0, 2)
            yield "token", {"delta": fallback_msg}
            ops_meta = self._record_day19_trace(
                query=cleaned_query,
                trace=trace,
                total_ms=total_ms,
                status="abstain" if not docs else "degraded",
                thread_id=thread_id,
                docs_count=len(docs),
                ttft_ms=total_ms,
                tokens_per_sec=0.0,
                model_tier=inference_tier,
            )
            yield "done", {
                "trace_id": ops_meta["trace_id"],
                "status": "abstain" if not docs else "degraded",
                "ttft_ms": total_ms,
                "tokens_per_sec": 0.0,
                "total_ms": total_ms,
                "estimated_cost_usd": ops_meta["estimated_cost_usd"],
            }
            return

        sys_prompt, user_prompt = build_messages(
            cleaned_query,
            docs,
            max_context_chars=effective_cfg.max_context_chars,
            min_score=effective_cfg.min_relevance_threshold,
            score_dropoff=effective_cfg.context_score_dropoff,
        )
        tier_overrides: Dict[str, Any] = {"system_prompt": sys_prompt}
        if temperature is not None:
            tier_overrides["temperature"] = temperature
        if max_tokens is not None:
            tier_overrides["max_tokens"] = max_tokens
        if seed is not None:
            tier_overrides["seed"] = seed
        inf_cfg = inference_profile_for_tier(inference_tier, **tier_overrides)

        t_stream0 = time.perf_counter()
        first_tok_at: Optional[float] = None
        chunks_out: List[str] = []
        status = "ok"
        err_type: Optional[str] = None
        try:
            try:
                gen = self.llm.stream(user_prompt, inference_config=inf_cfg)
            except TypeError:
                gen = self.llm.stream(f"{sys_prompt}\n\n{user_prompt}")
            for delta in gen:
                if not delta:
                    continue
                if first_tok_at is None:
                    first_tok_at = time.perf_counter()
                chunks_out.append(delta)
                yield "token", {"delta": delta}
        except Exception as exc:
            status = "degraded"
            err_type = type(exc).__name__
            fallback_txt = build_degraded_response(docs, exc)
            chunks_out.append(fallback_txt)
            yield "token", {"delta": fallback_txt}

        stream_s = max(1e-6, time.perf_counter() - t_stream0)
        full_answer = "".join(chunks_out)
        safe_answer, _ = check_output_safety(full_answer, authorized_patient_ids=authorized_patient_ids)
        ttft_ms = round(((first_tok_at - t_start) * 1000.0) if first_tok_at else (stream_s * 1000.0), 2)
        out_tok_est = max(len(chunks_out), len(full_answer) // 4) if full_answer else 0
        tps = round(out_tok_est / stream_s, 2) if out_tok_est else 0.0
        in_tok_est = max(1, (len(sys_prompt) + len(user_prompt)) // 4)
        self._record_llm_usage(f"{sys_prompt}\n{user_prompt}", full_answer)
        total_ms = round((time.perf_counter() - t_start) * 1000.0, 2)
        trace["llm_ms"] = round(stream_s * 1000.0, 2)
        trace["model_tier"] = inf_cfg.tier
        if status == "ok" and use_cache and self.cache is not None and safe_answer:
            self.cache.set(
                query=cleaned_query,
                answer=safe_answer,
                sources=docs,
                trace=trace,
                corpus_fingerprint=fp,
                authorized_patient_ids=authorized_patient_ids,
            )
        ops_meta = self._record_day19_trace(
            query=cleaned_query,
            trace=trace,
            total_ms=total_ms,
            status=status,
            error_type=err_type,
            thread_id=thread_id,
            docs_count=len(docs),
            ttft_ms=ttft_ms,
            tokens_per_sec=tps,
            model_tier=inf_cfg.tier,
            fallback_used=bool(getattr(self.llm, "last_fallback_used", False)),
        )
        yield "done", {
            "trace_id": ops_meta["trace_id"],
            "status": status,
            "ttft_ms": ttft_ms,
            "tokens_per_sec": tps,
            "input_tokens": in_tok_est,
            "output_tokens": out_tok_est,
            "total_ms": total_ms,
            "model_tier": inf_cfg.tier,
            "fallback_used": bool(getattr(self.llm, "last_fallback_used", False)),
            "estimated_cost_usd": ops_meta["estimated_cost_usd"],
        }

    # ── Full pipeline (with optional Cache + Reliability + Observability) ────

    def run_with_details(
        self,
        query: str,
        mode: Optional[str] = None,
        top_k: Optional[int] = None,
        use_rewriter: bool = False,
        use_multi_query: bool = False,
        use_reranker: Optional[bool] = None,
        use_hyde: bool = False,
        chunking_strategy: Optional[str] = None,
        config: Optional[RetrievalConfig] = None,
        use_cache: bool = True,
        adaptive_rag: bool = False,
        use_graph_rag: Optional[bool] = None,
        agentic_rag: bool = False,
        agent_mode: str = "rule",
        patient_id: Optional[str] = None,
        multi_agent_rag: bool = False,
        thread_id: str = "default",
        authorized_patient_ids: Optional[List[str]] = None,
        require_human_review: bool = False,
        parallel_graph: bool = True,
        orchestration_mode: Optional[str] = None,
        metadata_filter: Optional[Dict[str, Any]] = None,
        inference_tier: str = "synthesis",
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
        seed: Optional[int] = None,
    ) -> Dict[str, Any]:
        """Execute end-to-end RAG with validation, cache lookup, retries, and logging."""
        t_start = time.perf_counter()
        self._begin_token_tracking()
        cleaned_query = validate_query(query)
        cfg = config or self.retrieval_config
        active_strategy = (chunking_strategy or self.chunking_strategy).lower()
        resolved_mode = normalize_retrieval_mode(mode if mode is not None else cfg.mode)

        sec_decision = self.security_guard.inspect_query(
            cleaned_query,
            authorized_patient_ids=authorized_patient_ids,
            explicit_patient_id=patient_id,
        )
        if sec_decision.blocked:
            is_acl_block = sec_decision.risk_category == "cross_patient_acl"
            sec_struct = build_abstention_structured_output(
                reason=sec_decision.reason,
                missing_evidence=[sec_decision.owasp_category],
                patient_ids=[],
                retrieved_documents=[],
                authorized_patient_ids=authorized_patient_ids,
                access_denied=is_acl_block,
            )
            sec_answer = sec_struct.get("summary") or sec_decision.reason
            total_ms = round((time.perf_counter() - t_start) * 1000.0, 2)
            sec_trace: Dict[str, Any] = {
                "mode": "security_guardrail",
                "original_query_hash_only": True,
                "security_guard": sec_decision.to_dict(),
                "indirect_injections_sanitized": 0,
                "cache_hit": False,
                "cache_type": None,
                "retrieval_ms": 0.0,
                "rerank_ms": 0.0,
                "llm_ms": 0.0,
                "total_ms": total_ms,
                "structured_output": sec_struct,
            }
            if self.logger is not None:
                self.logger.log_query_event(
                    query=cleaned_query,
                    mode=resolved_mode,
                    chunking_strategy=active_strategy,
                    retrieval_ms=0.0,
                    rerank_ms=0.0,
                    llm_ms=0.0,
                    total_ms=total_ms,
                    cache_hit=False,
                    chunks_returned=0,
                    chunks_filtered=0,
                    status="security_blocked",
                    error_type=sec_decision.risk_category,
                )
            ops_meta = self._record_day19_trace(
                query=cleaned_query,
                trace=sec_trace,
                total_ms=total_ms,
                status="security_blocked",
                error_type=sec_decision.risk_category,
                structured_output=sec_struct,
                patient_ids=sec_decision.requested_patient_ids,
                thread_id=thread_id,
                cache_hit=False,
                docs_count=0,
            )
            return {
                "answer": sec_answer,
                "proposed_summary": sec_answer,
                "sources": [],
                "trace": sec_trace,
                **ops_meta,
                "thread_id": thread_id,
                "approval_status": "not_required",
                "pending_review": False,
                "reviewed_summary": "",
                "interrupt_payload": None,
                "agent_messages": [],
                "conflicts_detected": [],
                "coordination_status": "abstained",
                "contract_violations": [],
                "effective_confidence": 0.0,
                "structured_output": sec_struct,
                "output_validation_errors": [],
                "security_guard": sec_decision.to_dict(),
                "indirect_injections_sanitized": 0,
                "cache_hit": False,
                "cache_type": None,
                "cache_similarity": None,
                "corpus_fingerprint": "",
                "latency_ms": {
                    "retrieval_ms": 0.0,
                    "rerank_ms": 0.0,
                    "llm_ms": 0.0,
                    "total_ms": total_ms,
                },
            }

        effective_cfg = RetrievalConfig(
            mode=resolved_mode,  # type: ignore[arg-type]
            dense_top_k=cfg.dense_top_k,
            bm25_top_k=cfg.bm25_top_k,
            final_top_k=top_k if top_k is not None else cfg.final_top_k,
            dense_weight=cfg.dense_weight,
            bm25_weight=cfg.bm25_weight,
            rrf_k=cfg.rrf_k,
            min_relevance_threshold=cfg.min_relevance_threshold,
            rerank_enabled=(
                use_reranker
                if use_reranker is not None
                else (cfg.rerank_enabled if resolved_mode == "hybrid_rrf_rerank" else False)
            ),
            rerank_top_k=top_k if top_k is not None else cfg.rerank_top_k,
            rerank_strategy=getattr(cfg, "rerank_strategy", "cross_encoder"),
            rerank_batch_size=getattr(cfg, "rerank_batch_size", 16),
            max_context_chars=getattr(cfg, "max_context_chars", None),
            context_score_dropoff=getattr(cfg, "context_score_dropoff", None),
        )
        effective_filter: Optional[Dict[str, Any]] = dict(metadata_filter) if metadata_filter else None
        if patient_id or authorized_patient_ids is not None:
            effective_filter = dict(effective_filter or {})
            if patient_id and "patient_id" not in effective_filter:
                effective_filter["patient_id"] = patient_id
            if authorized_patient_ids is not None and "authorized_patient_ids" not in effective_filter:
                effective_filter["authorized_patient_ids"] = list(authorized_patient_ids)

        graph_enabled = self.default_use_graph_rag if use_graph_rag is None else bool(use_graph_rag)
        fp_tags = []
        if multi_agent_rag:
            fp_tags.append(f"multi_agent:{thread_id}")
        if agentic_rag:
            fp_tags.append(f"agentic:{agent_mode}")
        if adaptive_rag:
            fp_tags.append("adaptive")
        if graph_enabled:
            fp_tags.append("graph")
        if effective_filter:
            fp_tags.append(
                "filter:" + hashlib.sha256(str(sorted(effective_filter.items())).encode("utf-8")).hexdigest()[:10]
            )
        fingerprint_strategy = f"{active_strategy}:{':'.join(fp_tags)}" if fp_tags else active_strategy
        fingerprint = self.get_corpus_fingerprint(
            chunking_strategy=fingerprint_strategy,
            config=effective_cfg,
            authorized_patient_ids=authorized_patient_ids,
        )

        # 1. Semantic / Exact Cache lookup (bypass cache during HITL review or active multi-turn threads)
        bypass_cache = bool(require_human_review or (multi_agent_rag and len(self.memory.get_thread_history(thread_id)) > 0))
        if use_cache and not bypass_cache and self.cache is not None:
            cached = self.cache.get(
                cleaned_query,
                corpus_fingerprint=fingerprint,
                authorized_patient_ids=authorized_patient_ids,
            )
            if cached is not None:
                total_ms = round((time.perf_counter() - t_start) * 1000.0, 2)
                trace = dict(cached.get("trace", {}))
                trace["cache_hit"] = True
                trace["cache_type"] = cached.get("cache_type")
                trace["cache_similarity"] = cached.get("cache_similarity")
                trace["corpus_fingerprint"] = fingerprint

                if self.logger is not None:
                    self.logger.log_query_event(
                        query=cleaned_query,
                        mode=resolved_mode,
                        chunking_strategy=active_strategy,
                        retrieval_ms=0.0,
                        rerank_ms=0.0,
                        llm_ms=0.0,
                        total_ms=total_ms,
                        cache_hit=True,
                        cache_type=cached.get("cache_type"),
                        chunks_returned=len(cached.get("sources", [])),
                        chunks_filtered=0,
                        status="ok",
                    )
                ops_meta = self._record_day19_trace(
                    query=cleaned_query,
                    trace=trace,
                    total_ms=total_ms,
                    status="ok",
                    structured_output=trace.get("structured_output"),
                    patient_ids=trace.get("patient_ids"),
                    thread_id=thread_id,
                    cache_hit=True,
                    docs_count=len(cached.get("sources", [])),
                )

                return {
                    "answer": cached["answer"],
                    "sources": cached.get("sources", []),
                    "trace": trace,
                    **ops_meta,
                    "cache_hit": True,
                    "cache_type": cached.get("cache_type"),
                    "cache_similarity": cached.get("cache_similarity"),
                    "corpus_fingerprint": fingerprint,
                    "latency_ms": {
                        "retrieval_ms": 0.0,
                        "rerank_ms": 0.0,
                        "llm_ms": 0.0,
                        "total_ms": total_ms,
                    },
                }

        # 2m. Multi-Agent LangGraph Orchestration path (Days 11-13 Parallel Subgraphs & Memory/HITL)
        if multi_agent_rag:
            if chunking_strategy:
                self.chunking_strategy = active_strategy
            exec_mode = (
                orchestration_mode
                if orchestration_mode in ("sequential", "parallel")
                else ("parallel" if parallel_graph else "sequential")
            )
            ma_res = self.multi_agent.run(
                question=cleaned_query,
                patient_id=patient_id,
                thread_id=thread_id,
                authorized_patient_ids=authorized_patient_ids,
                require_human_review=require_human_review,
                execution_mode=exec_mode,
            )
            trace = ma_res["trace"]
            docs = ma_res["sources"]
            answer = ma_res["answer"]
            safe_ma_ans, ma_out_audit = check_output_safety(
                answer,
                authorized_patient_ids=authorized_patient_ids,
            )
            if not ma_out_audit.get("safe", True):
                answer = safe_ma_ans
            ind_sanitized = sum(
                int(step.get("indirect_injections_sanitized", 0) or 0)
                for step in (trace.get("agent_trace") or [])
                if isinstance(step, dict)
            )
            trace["security_guard"] = sec_decision.to_dict()
            trace["indirect_injections_sanitized"] = ind_sanitized
            trace["output_safety"] = ma_out_audit
            total_ms = round((time.perf_counter() - t_start) * 1000.0, 2)
            trace["cache_hit"] = False
            trace["cache_type"] = None
            trace["corpus_fingerprint"] = fingerprint
            trace["total_ms"] = total_ms
            if (
                use_cache
                and not bypass_cache
                and not ma_res.get("pending_review")
                and self.cache is not None
                and not ma_res["errors"]
            ):
                self.cache.set(
                    query=cleaned_query,
                    answer=answer,
                    sources=docs,
                    trace=trace,
                    corpus_fingerprint=fingerprint,
                    authorized_patient_ids=authorized_patient_ids,
                )
            if self.logger is not None:
                self.logger.log_query_event(
                    query=cleaned_query,
                    mode=trace.get("mode", "langgraph"),
                    chunking_strategy=active_strategy,
                    retrieval_ms=float(trace.get("retrieval_ms", 0.0)),
                    rerank_ms=0.0,
                    llm_ms=float(trace.get("llm_ms", 0.0)),
                    total_ms=total_ms,
                    cache_hit=False,
                    chunks_returned=len(docs),
                    chunks_filtered=0,
                    status=(
                        "pending_review"
                        if ma_res.get("pending_review")
                        else ("abstain" if not ma_res["evidence_sufficient"] else "ok")
                    ),
                )
            ma_status = (
                "pending_review"
                if ma_res.get("pending_review")
                else ("error" if ma_res.get("errors") and not ma_res.get("evidence_sufficient") else ("abstain" if not ma_res["evidence_sufficient"] else "ok"))
            )
            ops_meta = self._record_day19_trace(
                query=cleaned_query,
                trace=trace,
                total_ms=total_ms,
                status=ma_status,
                error_type="workflow_error" if ma_res.get("errors") else None,
                structured_output=ma_res.get("structured_output"),
                patient_ids=trace.get("patient_ids"),
                thread_id=ma_res.get("thread_id", thread_id),
                cache_hit=False,
                docs_count=len(docs),
                conflicts_count=len(ma_res.get("conflicts_detected") or []),
                hitl_paused=bool(ma_res.get("pending_review")),
            )
            return {
                "answer": answer,
                "proposed_summary": ma_res.get("proposed_summary", answer),
                "sources": docs,
                "trace": trace,
                **ops_meta,
                "thread_id": ma_res.get("thread_id", thread_id),
                "approval_status": ma_res.get("approval_status", "not_required"),
                "pending_review": ma_res.get("pending_review", False),
                "reviewed_summary": ma_res.get("reviewed_summary", ""),
                "interrupt_payload": ma_res.get("interrupt_payload"),
                "agent_messages": ma_res.get("agent_messages", []),
                "conflicts_detected": ma_res.get("conflicts_detected", []),
                "coordination_status": ma_res.get("coordination_status", "complete"),
                "contract_violations": ma_res.get("contract_violations", []),
                "effective_confidence": ma_res.get("effective_confidence", 1.0),
                "structured_output": ma_res.get("structured_output"),
                "output_validation_errors": ma_res.get("output_validation_errors", []),
                "security_guard": sec_decision.to_dict(),
                "indirect_injections_sanitized": ind_sanitized,
                "cache_hit": False,
                "cache_type": None,
                "cache_similarity": None,
                "corpus_fingerprint": fingerprint,
                "latency_ms": {
                    "retrieval_ms": float(trace.get("retrieval_ms", 0.0)),
                    "rerank_ms": 0.0,
                    "llm_ms": float(trace.get("llm_ms", 0.0)),
                    "total_ms": total_ms,
                },
            }

        # 2a. Agentic RAG & Tool Calling path (Day 10)
        if agentic_rag:
            if chunking_strategy:
                self.chunking_strategy = active_strategy
            agent_res = self.agent.run(
                question=cleaned_query,
                agent_mode=agent_mode,
                patient_id=patient_id,
                authorized_patient_ids=authorized_patient_ids,
            )
            trace = agent_res["trace"]
            docs = agent_res["sources"]
            answer = agent_res["answer"]
            total_ms = round((time.perf_counter() - t_start) * 1000.0, 2)
            trace["cache_hit"] = False
            trace["cache_type"] = None
            trace["corpus_fingerprint"] = fingerprint
            trace["total_ms"] = total_ms
            if use_cache and self.cache is not None:
                self.cache.set(
                    query=cleaned_query,
                    answer=answer,
                    sources=docs,
                    trace=trace,
                    corpus_fingerprint=fingerprint,
                    authorized_patient_ids=authorized_patient_ids,
                )
            if self.logger is not None:
                self.logger.log_query_event(
                    query=cleaned_query,
                    mode=trace.get("mode", "agentic"),
                    chunking_strategy=active_strategy,
                    retrieval_ms=float(trace.get("retrieval_ms", 0.0)),
                    rerank_ms=float(trace.get("rerank_ms", 0.0)),
                    llm_ms=float(trace.get("llm_ms", 0.0)),
                    total_ms=total_ms,
                    cache_hit=False,
                    chunks_returned=len(docs),
                    chunks_filtered=0,
                    status="abstain" if agent_res["abstained"] else "ok",
                )
            ops_meta = self._record_day19_trace(
                query=cleaned_query,
                trace=trace,
                total_ms=total_ms,
                status="abstain" if agent_res["abstained"] else "ok",
                thread_id=thread_id,
                cache_hit=False,
                docs_count=len(docs),
            )
            return {
                "answer": answer,
                "sources": docs,
                "trace": trace,
                **ops_meta,
                "cache_hit": False,
                "cache_type": None,
                "cache_similarity": None,
                "corpus_fingerprint": fingerprint,
                "latency_ms": {
                    "retrieval_ms": float(trace.get("retrieval_ms", 0.0)),
                    "rerank_ms": float(trace.get("rerank_ms", 0.0)),
                    "llm_ms": float(trace.get("llm_ms", 0.0)),
                    "total_ms": total_ms,
                },
            }

        # 2. Adaptive / Corrective RAG path (Day 8)
        if adaptive_rag:
            if chunking_strategy:
                self.chunking_strategy = active_strategy
            adaptive_res = self.adaptive_retriever.run(
                query=cleaned_query,
                top_k=top_k,
                config=effective_cfg,
                use_graph_rag=graph_enabled,
            )
            trace = adaptive_res["trace"]
            docs = adaptive_res["sources"]
            answer = adaptive_res["answer"]
            total_ms = round((time.perf_counter() - t_start) * 1000.0, 2)
            trace["cache_hit"] = False
            trace["cache_type"] = None
            trace["corpus_fingerprint"] = fingerprint
            trace["total_ms"] = total_ms
            if use_cache and self.cache is not None:
                self.cache.set(
                    query=cleaned_query,
                    answer=answer,
                    sources=docs,
                    trace=trace,
                    corpus_fingerprint=fingerprint,
                    authorized_patient_ids=authorized_patient_ids,
                )
            if self.logger is not None:
                self.logger.log_query_event(
                    query=cleaned_query,
                    mode=trace.get("mode", "adaptive"),
                    chunking_strategy=active_strategy,
                    retrieval_ms=float(trace.get("retrieval_ms", 0.0)),
                    rerank_ms=float(trace.get("rerank_ms", 0.0)),
                    llm_ms=float(trace.get("llm_ms", 0.0)),
                    total_ms=total_ms,
                    cache_hit=False,
                    chunks_returned=len(docs),
                    chunks_filtered=int(trace.get("chunks_filtered_count", 0)),
                    status="abstain" if adaptive_res["should_abstain"] else "ok",
                )
            ops_meta = self._record_day19_trace(
                query=cleaned_query,
                trace=trace,
                total_ms=total_ms,
                status="abstain" if adaptive_res["should_abstain"] else "ok",
                thread_id=thread_id,
                cache_hit=False,
                docs_count=len(docs),
            )
            return {
                "answer": answer,
                "sources": docs,
                "trace": trace,
                **ops_meta,
                "cache_hit": False,
                "cache_type": None,
                "cache_similarity": None,
                "corpus_fingerprint": fingerprint,
                "latency_ms": {
                    "retrieval_ms": float(trace.get("retrieval_ms", 0.0)),
                    "rerank_ms": float(trace.get("rerank_ms", 0.0)),
                    "llm_ms": float(trace.get("llm_ms", 0.0)),
                    "total_ms": total_ms,
                },
            }

        # 2b. Retrieve evidence (standard Day 1-7 + optional Day 9 GraphRAG)
        docs, trace = self.retrieve_with_trace(
            query=cleaned_query,
            top_k=top_k,
            mode=mode,
            use_rewriter=use_rewriter,
            use_multi_query=use_multi_query,
            use_reranker=use_reranker,
            use_hyde=use_hyde,
            chunking_strategy=active_strategy,
            config=effective_cfg,
            use_graph_rag=graph_enabled,
            metadata_filter=effective_filter,
        )

        # 3. Generate (or abstain safely if 0 chunks remain)
        status = "ok"
        error_type = None
        t_llm0 = time.perf_counter()
        docs, ctx_meta = select_context_chunks(
            docs,
            max_context_chars=effective_cfg.max_context_chars,
            min_score=effective_cfg.min_relevance_threshold,
            score_dropoff=effective_cfg.context_score_dropoff,
        )
        trace["context_selection"] = ctx_meta
        docs, sanitize_audit = sanitize_retrieved_documents(docs)
        ind_sanitized = int(sanitize_audit.get("injections_neutralized", 0))
        trace["security_guard"] = sec_decision.to_dict()
        trace["indirect_injections_sanitized"] = ind_sanitized
        if not docs:
            answer = NO_RELEVANT_CHUNKS_ABSTENTION
            llm_ms = 0.0
        else:
            sys_prompt, user_prompt = build_messages(
                cleaned_query,
                docs,
                max_context_chars=effective_cfg.max_context_chars,
                min_score=effective_cfg.min_relevance_threshold,
                score_dropoff=effective_cfg.context_score_dropoff,
            )
            inf_overrides: Dict[str, Any] = {"system_prompt": sys_prompt}
            if temperature is not None:
                inf_overrides["temperature"] = temperature
            if max_tokens is not None:
                inf_overrides["max_tokens"] = max_tokens
            if seed is not None:
                inf_overrides["seed"] = seed
            inf_cfg = inference_profile_for_tier(inference_tier, **inf_overrides)
            trace["model_tier"] = inf_cfg.tier
            try:
                answer = self.generate(user_prompt, inference_config=inf_cfg)
            except Exception as exc:
                status = "degraded"
                error_type = type(exc).__name__
                answer = build_degraded_response(docs, exc)
            llm_ms = round((time.perf_counter() - t_llm0) * 1000.0, 2)

        safe_answer, out_audit = check_output_safety(
            answer,
            authorized_patient_ids=authorized_patient_ids,
        )
        answer = safe_answer
        trace["output_safety"] = out_audit

        total_ms = round((time.perf_counter() - t_start) * 1000.0, 2)
        trace["cache_hit"] = False
        trace["cache_type"] = None
        trace["corpus_fingerprint"] = fingerprint
        trace["llm_ms"] = llm_ms

        # Store in cache only when response completed cleanly
        if use_cache and self.cache is not None and status == "ok":
            self.cache.set(
                query=cleaned_query,
                answer=answer,
                sources=docs,
                trace=trace,
                corpus_fingerprint=fingerprint,
                authorized_patient_ids=authorized_patient_ids,
            )

        if self.logger is not None:
            self.logger.log_query_event(
                query=cleaned_query,
                mode=resolved_mode,
                chunking_strategy=active_strategy,
                retrieval_ms=trace.get("retrieval_ms", 0.0),
                rerank_ms=trace.get("rerank_ms", 0.0),
                llm_ms=llm_ms,
                total_ms=total_ms,
                cache_hit=False,
                chunks_returned=len(docs),
                chunks_filtered=trace.get("chunks_filtered_count", 0),
                status=status,
                error_type=error_type,
            )
        ops_meta = self._record_day19_trace(
            query=cleaned_query,
            trace=trace,
            total_ms=total_ms,
            status="abstain" if not docs else status,
            error_type=error_type,
            thread_id=thread_id,
            cache_hit=False,
            docs_count=len(docs),
        )

        return {
            "answer": answer,
            "sources": docs,
            "trace": trace,
            **ops_meta,
            "security_guard": sec_decision.to_dict(),
            "indirect_injections_sanitized": ind_sanitized,
            "cache_hit": False,
            "cache_type": None,
            "cache_similarity": None,
            "corpus_fingerprint": fingerprint,
            "latency_ms": {
                "retrieval_ms": trace.get("retrieval_ms", 0.0),
                "rerank_ms": trace.get("rerank_ms", 0.0),
                "llm_ms": llm_ms,
                "total_ms": total_ms,
            },
        }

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
        use_cache: bool = True,
        adaptive_rag: bool = False,
        use_graph_rag: Optional[bool] = None,
        agentic_rag: bool = False,
        agent_mode: str = "rule",
        patient_id: Optional[str] = None,
        multi_agent_rag: bool = False,
        thread_id: str = "default",
        authorized_patient_ids: Optional[List[str]] = None,
        require_human_review: bool = False,
        parallel_graph: bool = True,
        orchestration_mode: Optional[str] = None,
        metadata_filter: Optional[Dict[str, Any]] = None,
    ) -> str:
        """Optimize -> Cache/Retrieve -> Threshold Check -> Prompt -> Generate."""
        result = self.run_with_details(
            query=query,
            mode=mode,
            use_rewriter=use_rewriter,
            use_multi_query=use_multi_query,
            use_reranker=use_reranker,
            use_hyde=use_hyde,
            chunking_strategy=chunking_strategy,
            config=config,
            use_cache=use_cache,
            adaptive_rag=adaptive_rag,
            use_graph_rag=use_graph_rag,
            agentic_rag=agentic_rag,
            agent_mode=agent_mode,
            patient_id=patient_id,
            multi_agent_rag=multi_agent_rag,
            thread_id=thread_id,
            authorized_patient_ids=authorized_patient_ids,
            require_human_review=require_human_review,
            parallel_graph=parallel_graph,
            orchestration_mode=orchestration_mode,
            metadata_filter=metadata_filter,
        )
        return result["answer"]

    def resume_review(
        self,
        thread_id: str,
        decision: str,
        reviewer: str = "Clinician",
        notes: str = "",
    ) -> Dict[str, Any]:
        """Resume a paused HITL clinical review checkpoint via LangGraph Command(resume=...)."""
        return self.multi_agent.resume_review(
            thread_id=thread_id,
            decision=decision,
            reviewer=reviewer,
            notes=notes,
        )

    def close(self) -> None:
        """Close pooled LLM HTTP clients, Redis cache connections, and Neo4j driver."""
        if self.cache is not None and hasattr(self.cache, "close"):
            try:
                self.cache.close()
            except Exception:
                pass
        if self.llm is not None and hasattr(self.llm, "close"):
            try:
                self.llm.close()
            except Exception:
                pass
        conn = getattr(self.graph_retriever, "conn", None)
        if conn is not None and hasattr(conn, "close"):
            try:
                conn.close()
            except Exception:
                pass
