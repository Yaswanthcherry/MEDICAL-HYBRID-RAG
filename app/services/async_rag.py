"""
Asynchronous FastAPI Production Backend for Medical Hybrid RAG (Day 7).

Endpoints:
  - GET  /health : Service health, indexed chunks, corpus fingerprint, cache & latency stats
  - POST /query  : Validated async query execution with SemanticCache, retries & telemetry
  - POST /ingest : Async concurrent batch document ingestion with cache invalidation
"""
from __future__ import annotations

import asyncio
import os
import sys
from typing import Any, Dict, List, Optional

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

_APP_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if _APP_DIR not in sys.path:
    sys.path.insert(0, _APP_DIR)

from cache.semantic_cache import SemanticCache
from ingestion.batch_processor import BatchDocumentProcessor
from llm.groq_llm import GroqLLM
from monitoring.rag_logger import RAGObservabilityLogger
from rag.pipeline import RAGPipeline
from retrieval.reranker import CrossEncoderReranker
from retrieval.retrieval_config import RetrievalConfig
from services.reliability import RAGValidationError, validate_query, validate_retrieval_params
from vectorstore.faiss_store import FAISSVectorStore


class QueryRequest(BaseModel):
    query: str = Field(..., description="Clinical question to answer")
    mode: Optional[str] = Field(default=None, description="Retrieval mode")
    top_k: Optional[int] = Field(default=None, description="Number of chunks to return (1-50)")
    min_relevance_threshold: Optional[float] = Field(default=None, description="Threshold in [0, 1]")
    use_cache: bool = Field(default=True, description="Enable semantic cache lookup")
    use_rewriter: bool = Field(default=False)
    use_multi_query: bool = Field(default=False)
    use_reranker: Optional[bool] = Field(default=None)
    use_hyde: bool = Field(default=False)
    multi_agent_rag: bool = Field(default=False)
    parallel_graph: bool = Field(default=True)
    thread_id: str = Field(default="default")
    authorized_patient_ids: Optional[List[str]] = Field(default=None)
    require_human_review: bool = Field(default=False)


class ReviewRequest(BaseModel):
    thread_id: str = Field(..., description="Checkpointed conversation thread ID")
    decision: str = Field(..., description="'approved' or 'rejected'")
    reviewer: str = Field(default="Clinician")
    notes: str = Field(default="")


class IngestRequest(BaseModel):
    paths: List[str] = Field(
        default_factory=lambda: [
            os.path.abspath(os.path.join(_APP_DIR, "..", "data", "synthetic_medical_reports.md"))
        ],
        description="List of file or directory paths to ingest",
    )
    chunking_strategy: str = Field(default="contextual")
    batch_size: int = Field(default=32, ge=1, le=256)
    reset_index: bool = Field(default=False)


def build_default_pipeline() -> RAGPipeline:
    store = FAISSVectorStore()
    store.load()
    api_key = os.getenv("GROQ_API_KEY", "")
    llm = GroqLLM(api_key=api_key) if api_key else None
    cache = SemanticCache(embed_fn=store._embed, similarity_threshold=0.90)
    logger = RAGObservabilityLogger()
    cfg = RetrievalConfig(
        mode="hybrid_rrf_rerank",
        dense_top_k=15,
        bm25_top_k=15,
        final_top_k=5,
        rerank_top_k=5,
        rrf_k=60,
        rerank_enabled=True,
    )
    pipeline = RAGPipeline(
        vector_store=store,
        llm=llm,
        reranker=CrossEncoderReranker(),
        chunking_strategy="contextual",
        retrieval_config=cfg,
        cache=cache,
        logger=logger,
    )
    if store.document_count > 0 and not pipeline.bm25_retriever.documents:
        pipeline.bm25_retriever.index_documents(store._documents)
    return pipeline


def create_app(pipeline: Optional[RAGPipeline] = None) -> FastAPI:
    """Create a FastAPI app bound to *pipeline* (or a lazy-initialized default)."""
    api = FastAPI(
        title="Medical Hybrid RAG API",
        version="1.0.0",
        description="Production Async Clinical Hybrid RAG with Semantic Cache, Batch Ingestion & Observability",
    )
    state: Dict[str, Any] = {
        "pipeline": pipeline,
        "batch_processor": BatchDocumentProcessor(batch_size=32, max_workers=4),
    }

    def _get_pipeline() -> RAGPipeline:
        if state["pipeline"] is None:
            state["pipeline"] = build_default_pipeline()
        return state["pipeline"]

    @api.get("/health")
    async def health() -> Dict[str, Any]:
        p = _get_pipeline()
        doc_count = p.vector_store.document_count if p.vector_store else 0
        return {
            "status": "ok",
            "indexed_chunks": doc_count,
            "chunking_strategy": p.chunking_strategy,
            "corpus_fingerprint": p.get_corpus_fingerprint(),
            "cache": p.cache.stats() if p.cache else {"enabled": False},
            "observability": p.logger.get_summary() if p.logger else {"enabled": False},
        }

    @api.post("/query")
    async def query_endpoint(req: QueryRequest) -> Dict[str, Any]:
        p = _get_pipeline()
        try:
            cleaned_q = validate_query(req.query)
            norm_mode, norm_k, norm_thresh = validate_retrieval_params(
                mode=req.mode,
                top_k=req.top_k,
                min_relevance_threshold=req.min_relevance_threshold,
            )
        except RAGValidationError as exc:
            raise HTTPException(status_code=422, detail=exc.to_dict())

        cfg = RetrievalConfig(
            mode=norm_mode or p.retrieval_config.mode,  # type: ignore[arg-type]
            dense_top_k=p.retrieval_config.dense_top_k,
            bm25_top_k=p.retrieval_config.bm25_top_k,
            final_top_k=norm_k or p.retrieval_config.final_top_k,
            dense_weight=p.retrieval_config.dense_weight,
            bm25_weight=p.retrieval_config.bm25_weight,
            rrf_k=p.retrieval_config.rrf_k,
            min_relevance_threshold=(
                norm_thresh
                if req.min_relevance_threshold is not None
                else p.retrieval_config.min_relevance_threshold
            ),
            rerank_enabled=(
                req.use_reranker
                if req.use_reranker is not None
                else p.retrieval_config.rerank_enabled
            ),
            rerank_top_k=norm_k or p.retrieval_config.rerank_top_k,
        )

        result = await asyncio.to_thread(
            p.run_with_details,
            query=cleaned_q,
            mode=norm_mode,
            top_k=norm_k,
            use_rewriter=req.use_rewriter,
            use_multi_query=req.use_multi_query,
            use_reranker=req.use_reranker,
            use_hyde=req.use_hyde,
            config=cfg,
            use_cache=req.use_cache,
            multi_agent_rag=(req.multi_agent_rag or req.require_human_review),
            parallel_graph=req.parallel_graph,
            thread_id=req.thread_id,
            authorized_patient_ids=req.authorized_patient_ids,
            require_human_review=req.require_human_review,
        )
        citations = [
            {
                "chunk_id": s.get("chunk_id"),
                "source": os.path.basename(str(s.get("source", "unknown"))),
                "document_id": s.get("document_id"),
                "section": s.get("section"),
                "relevance_score": s.get("relevance_score"),
                "text": (s.get("original_text") or s.get("text", ""))[:400],
            }
            for s in result.get("sources", [])
        ]
        return {
            "answer": result["answer"],
            "citations": citations,
            "thread_id": result.get("thread_id", req.thread_id),
            "approval_status": result.get("approval_status", "not_required"),
            "pending_review": result.get("pending_review", False),
            "reviewed_summary": result.get("reviewed_summary", ""),
            "interrupt_payload": result.get("interrupt_payload"),
            "coordination_status": result.get("coordination_status", "complete"),
            "effective_confidence": result.get("effective_confidence", 1.0),
            "conflicts_detected": result.get("conflicts_detected", []),
            "contract_violations": result.get("contract_violations", []),
            "agent_messages": result.get("agent_messages", []),
            "structured_output": result.get("structured_output"),
            "output_validation_errors": result.get("output_validation_errors", []),
            "trace_id": result.get("trace_id"),
            "prompt_version": result.get("prompt_version"),
            "span_timings_ms": result.get("span_timings_ms", {}),
            "token_usage": result.get("token_usage", {}),
            "estimated_cost_usd": result.get("estimated_cost_usd", 0.0),
            "cache_hit": result["cache_hit"],
            "cache_type": result["cache_type"],
            "cache_similarity": result["cache_similarity"],
            "corpus_fingerprint": result["corpus_fingerprint"],
            "latency_ms": result["latency_ms"],
        }

    @api.post("/review")
    async def review_endpoint(req: ReviewRequest) -> Dict[str, Any]:
        p = _get_pipeline()
        if req.decision.strip().lower() not in ("approve", "approved", "reject", "rejected"):
            raise HTTPException(status_code=422, detail="decision must be 'approved' or 'rejected'")
        return await asyncio.to_thread(
            p.resume_review,
            req.thread_id,
            req.decision,
            req.reviewer,
            req.notes,
        )

    @api.post("/ingest")
    async def ingest_endpoint(req: IngestRequest) -> Dict[str, Any]:
        p = _get_pipeline()
        bp: BatchDocumentProcessor = state["batch_processor"]
        bp.batch_size = req.batch_size

        report = await asyncio.to_thread(
            bp.ingest_paths,
            p,
            req.paths,
            req.chunking_strategy,
            req.reset_index,
            True,
        )
        if p.logger is not None:
            p.logger.log_ingest_event(
                chunking_strategy=report["chunking_strategy"],
                files_processed=report["files_processed"],
                files_failed=len(report["files_failed"]),
                total_chunks=report["total_chunks"],
                total_ms=report["total_ms"],
                docs_per_sec=report["docs_per_sec"],
                chunks_per_sec=report["chunks_per_sec"],
            )
        report["corpus_fingerprint"] = p.get_corpus_fingerprint()
        return report

    @api.get("/observability/metrics")
    async def observability_metrics():
        p = _get_pipeline()
        if getattr(p, "metrics", None) is None:
            raise HTTPException(status_code=503, detail="Observability metrics aggregator is not initialized.")
        return p.metrics.summarize()

    @api.get("/observability/traces")
    async def observability_traces(limit: int = 20):
        if limit < 1 or limit > 200:
            raise HTTPException(status_code=422, detail="limit must be between 1 and 200")
        p = _get_pipeline()
        if getattr(p, "tracer", None) is None:
            raise HTTPException(status_code=503, detail="Request tracer is not initialized.")
        return {
            "traces": p.tracer.get_recent_traces(limit=limit),
            "prompt_version": p.tracer.prompt_version,
            "hooks": p.tracer.hooks_status(),
        }

    return api


app = create_app()
