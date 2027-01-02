"""
Asynchronous FastAPI Production Backend for Medical Hybrid RAG (Days 7–20).

Endpoints:
  - GET  /health/live           : Zero-blocking liveness probe
  - GET  /health/ready          : Dependency-aware readiness probe (FAISS, Neo4j/snapshot, LLM, Cache)
  - GET  /health                : Combined operational summary
  - POST /query                 : Validated async query execution with Semantic/Redis Cache & telemetry
  - POST /review                : Resume paused Day 12 HITL review checkpoints
  - POST /ingest                : Synchronous async-offloaded batch ingestion
  - POST /ingest/async          : Non-blocking background ingestion job queue (HTTP 202)
  - GET  /jobs/{job_id}         : Background ingestion job status polling
  - GET  /jobs                  : Recent background ingestion jobs
  - GET  /observability/metrics : Day 19 SLA / latency / cost metrics aggregator
  - GET  /observability/traces  : Day 19 PHI-safe request trace log tail
"""
from __future__ import annotations

import asyncio
import json
import os
import sys
import tempfile
import threading
import uuid
from contextlib import asynccontextmanager
from typing import Any, Dict, List, Optional, Sequence

from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel, Field

_APP_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if _APP_DIR not in sys.path:
    sys.path.insert(0, _APP_DIR)

from cache.redis_cache import RedisSemanticCache
from ingestion.batch_processor import BatchDocumentProcessor
from llm.groq_llm import GroqLLM
from monitoring.feedback_logger import AnalyticsEventStore, FeedbackLogger
from monitoring.rag_logger import RAGObservabilityLogger
from rag.pipeline import RAGPipeline
from retrieval.reranker import CrossEncoderReranker
from retrieval.retrieval_config import RetrievalConfig
from services.job_queue import BackgroundIngestionQueue
from services.rate_limiter import RateLimitMiddleware, SlidingWindowRateLimiter
from services.reliability import (
    RAGTimeoutError,
    RAGValidationError,
    shutdown_shared_executor,
    validate_query,
    validate_retrieval_params,
)
from services.security import (
    APIAuthAndSecurityMiddleware,
    get_allowed_origins,
    resolve_effective_authorized_patients,
)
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
    temperature: Optional[float] = Field(default=None, ge=0.0, le=2.0)
    max_tokens: Optional[int] = Field(default=None, ge=16, le=4096)
    seed: Optional[int] = Field(default=None)
    inference_tier: str = Field(default="synthesis")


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
    confirm_destructive: bool = Field(default=False)
    idempotency_key: Optional[str] = Field(default=None)


class ExportReportRequest(BaseModel):
    thread_id: str = Field(..., description="Checkpointed HITL conversation thread ID")
    format: str = Field(default="json")


class FeedbackRequest(BaseModel):
    helpful: bool
    view_mode: str = Field(default="patient")
    retrieval_mode: str = Field(default="auto")
    mode_used: str = Field(default="fast")
    latency_ms: float = Field(default=0.0, ge=0.0)
    comment: Optional[str] = Field(default="")
    session_id: Optional[str] = Field(default=None)


class AnalyticsEventRequest(BaseModel):
    event_type: str = Field(..., min_length=2, max_length=40)
    session_id: Optional[str] = Field(default=None, max_length=64)
    tab: Optional[str] = Field(default=None, max_length=24)
    retrieval_mode: Optional[str] = Field(default=None, max_length=32)
    mode_used: Optional[str] = Field(default=None, max_length=32)
    view_mode: Optional[str] = Field(default=None, max_length=24)
    latency_ms: Optional[float] = Field(default=None, ge=0.0)
    ttft_ms: Optional[float] = Field(default=None, ge=0.0)
    abstained: Optional[bool] = Field(default=None)
    sample_target: Optional[str] = Field(default=None, max_length=32)
    file_type: Optional[str] = Field(default=None, max_length=16)
    chunks_added: Optional[int] = Field(default=None, ge=0)
    rating: Optional[str] = Field(default=None, max_length=24)


class TextIngestRequest(BaseModel):
    filename: str = Field(..., min_length=1, max_length=120)
    content: str = Field(..., min_length=1)
    chunking_strategy: str = Field(default="contextual")
    reset_index: bool = Field(default=False)
    confirm_destructive: bool = Field(default=False)


def get_app_env() -> str:
    return os.getenv("APP_ENV", "development").strip().lower() or "development"


def maybe_auto_ingest(pipeline: RAGPipeline, corpus_path: Optional[str] = None) -> bool:
    """Bootstrap default clinical corpus when vector store is empty and AUTO_INGEST_ON_EMPTY=true."""
    auto_flag = os.getenv("AUTO_INGEST_ON_EMPTY", "false").strip().lower() in ("1", "true", "yes", "on")
    if not auto_flag or pipeline.vector_store is None or pipeline.vector_store.document_count > 0:
        return False
    target = corpus_path or os.path.abspath(
        os.path.join(_APP_DIR, "..", "data", "synthetic_medical_reports.md")
    )
    if not os.path.exists(target):
        return False
    strategy = "contextual" if pipeline.llm is not None else "fixed"
    pipeline.ingest(target, chunking_strategy=strategy, reset_index=True)
    return True


def build_default_pipeline() -> RAGPipeline:
    store = FAISSVectorStore()
    store.load()
    api_key = os.getenv("GROQ_API_KEY", "")
    llm = GroqLLM(api_key=api_key) if api_key else None
    cache = RedisSemanticCache(embed_fn=store._embed, similarity_threshold=0.90)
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
    maybe_auto_ingest(pipeline)
    if store.document_count > 0 and not pipeline.bm25_retriever.documents:
        pipeline.bm25_retriever.index_documents(store._documents)
    return pipeline


def create_app(
    pipeline: Optional[RAGPipeline] = None,
    *,
    api_keys: Optional[Sequence[str]] = None,
    require_auth: Optional[bool] = None,
    max_request_bytes: Optional[int] = None,
    rate_limit_rpm: Optional[int] = None,
    rate_limit_enabled: bool = True,
    redis_url: Optional[str] = None,
    max_ingest_concurrency: int = 2,
    max_concurrent_queries: Optional[int] = None,
    query_queue_timeout_s: Optional[float] = None,
    require_hitl_for_writes: Optional[bool] = None,
    persist_jobs_path: Optional[str] = None,
    api_key_scopes: Optional[Dict[str, Sequence[str]]] = None,
    admin_key: Optional[str] = None,
) -> FastAPI:
    """Create a production FastAPI app with lifespan, security, rate limiting & job queue."""
    rate_limiter = SlidingWindowRateLimiter(
        max_requests=rate_limit_rpm,
        redis_url=redis_url,
    )
    job_queue = BackgroundIngestionQueue(
        max_concurrency=max_ingest_concurrency,
        persist_path=persist_jobs_path,
    )
    env_max_q = os.getenv("MAX_CONCURRENT_QUERIES", "16").strip()
    try:
        resolved_max_q = max(1, int(max_concurrent_queries if max_concurrent_queries is not None else env_max_q))
    except ValueError:
        resolved_max_q = 16
    env_q_to = os.getenv("QUERY_QUEUE_TIMEOUT_S", "0.25").strip()
    try:
        resolved_q_to = max(0.01, float(query_queue_timeout_s if query_queue_timeout_s is not None else env_q_to))
    except ValueError:
        resolved_q_to = 0.25

    resolved_write_hitl = (
        bool(require_hitl_for_writes)
        if require_hitl_for_writes is not None
        else (
            get_app_env() in ("prod", "production")
            or os.getenv("REQUIRE_HITL_FOR_WRITES", "").strip().lower() in ("1", "true", "yes", "on")
        )
    )

    feedback_logger = FeedbackLogger()
    analytics_store = AnalyticsEventStore()

    state: Dict[str, Any] = {
        "pipeline": pipeline,
        "batch_processor": BatchDocumentProcessor(batch_size=32, max_workers=4),
        "rate_limiter": rate_limiter,
        "job_queue": job_queue,
        "feedback_logger": feedback_logger,
        "analytics_store": analytics_store,
        "max_concurrent_queries": resolved_max_q,
        "query_queue_timeout_s": resolved_q_to,
        "require_hitl_for_writes": resolved_write_hitl,
        "query_semaphore": None,
        "query_semaphore_loop": None,
        "active_queries": 0,
        "rejected_busy": 0,
        "shutting_down": False,
        "shutdown_summary": None,
    }

    def _get_query_semaphore() -> asyncio.Semaphore:
        loop = asyncio.get_running_loop()
        if state["query_semaphore"] is None or state["query_semaphore_loop"] is not loop:
            state["query_semaphore"] = asyncio.Semaphore(state["max_concurrent_queries"])
            state["query_semaphore_loop"] = loop
        return state["query_semaphore"]

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        state["shutting_down"] = False
        try:
            yield
        finally:
            state["shutting_down"] = True
            queue_report = await job_queue.shutdown(timeout_s=5.0)
            rate_limiter.close()
            if state["pipeline"] is not None and hasattr(state["pipeline"], "close"):
                state["pipeline"].close()
            shutdown_shared_executor(wait=False)
            state["shutdown_summary"] = {
                "shutting_down": True,
                "jobs": queue_report,
                "rate_limiter_closed": True,
                "executor_shutdown": True,
            }

    api = FastAPI(
        title="Medical Hybrid RAG API",
        version="1.1.0",
        description="Production Async Clinical Hybrid RAG with Redis Cache, Rate Limiting, Async Jobs & Observability",
        lifespan=lifespan,
    )
    api.state.rag_state = state

    @api.exception_handler(RAGTimeoutError)
    async def _timeout_exception_handler(_request: Request, exc: RAGTimeoutError):
        req_id = f"req-{uuid.uuid4().hex[:10]}"
        return JSONResponse(
            status_code=504,
            content={
                "error": "GATEWAY_TIMEOUT",
                "message": "Upstream retrieval or generation exceeded the request timeout.",
                "request_id": req_id,
            },
        )

    @api.exception_handler(Exception)
    async def _unhandled_exception_handler(_request: Request, _exc: Exception):
        req_id = f"req-{uuid.uuid4().hex[:10]}"
        return JSONResponse(
            status_code=500,
            content={
                "error": "INTERNAL_SERVER_ERROR",
                "message": "An unexpected internal error occurred. Refer to request_id for diagnostics.",
                "request_id": req_id,
            },
        )

    # Middleware order: innermost Auth/Size -> RateLimit -> outermost CORS (so 401/403/429 include CORS headers)
    api.add_middleware(
        APIAuthAndSecurityMiddleware,
        api_keys=api_keys,
        require_auth=require_auth,
        max_request_bytes=max_request_bytes,
        api_key_scopes=api_key_scopes,
    )
    api.add_middleware(
        RateLimitMiddleware,
        limiter=rate_limiter,
        enabled=rate_limit_enabled,
    )
    api.add_middleware(
        CORSMiddleware,
        allow_origins=get_allowed_origins(),
        allow_credentials=False,
        allow_methods=["GET", "POST", "OPTIONS"],
        allow_headers=[
            "Authorization",
            "Content-Type",
            "X-API-Key",
            "X-Admin-Key",
            "X-HITL-Approved",
            "Idempotency-Key",
            "X-Idempotency-Key",
        ],
    )

    def _build_query_retrieval_config(p: RAGPipeline, req: QueryRequest):
        cleaned_q = validate_query(req.query)
        norm_mode, norm_k, norm_thresh = validate_retrieval_params(
            mode=req.mode,
            top_k=req.top_k,
            min_relevance_threshold=req.min_relevance_threshold,
        )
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
        return cleaned_q, norm_mode, norm_k, cfg

    def _enforce_destructive_write_hitl(req: IngestRequest, request: Request) -> None:
        if req.reset_index and state["require_hitl_for_writes"]:
            hdr_ok = request.headers.get("x-hitl-approved", "").strip().lower() in ("1", "true", "yes")
            if not (req.confirm_destructive or hdr_ok):
                raise HTTPException(
                    status_code=409,
                    detail={
                        "error": "HITL_APPROVAL_REQUIRED",
                        "message": (
                            "Destructive index reset (reset_index=true) requires explicit "
                            "confirm_destructive=true or X-HITL-Approved: true."
                        ),
                    },
                )

    def _get_pipeline() -> RAGPipeline:
        if state["pipeline"] is None:
            state["pipeline"] = build_default_pipeline()
        return state["pipeline"]

    @api.get("/health/live")
    async def health_live() -> Dict[str, Any]:
        if state["shutting_down"]:
            raise HTTPException(
                status_code=503,
                detail={"status": "shutting_down", "active_jobs": job_queue.active_count()},
            )
        return {
            "status": "alive",
            "active_jobs": job_queue.active_count(),
        }

    @api.get("/health/ready")
    async def health_ready() -> Dict[str, Any]:
        if state["shutting_down"]:
            raise HTTPException(
                status_code=503,
                detail={"status": "shutting_down", "ready": False},
            )
        try:
            p = _get_pipeline()
        except Exception as exc:
            raise HTTPException(
                status_code=503,
                detail={"status": "not_ready", "ready": False, "error": str(exc)},
            )

        doc_count = p.vector_store.document_count if p.vector_store else 0
        graph_status = (
            p.graph_retriever.conn.test_connection()
            if getattr(p, "graph_retriever", None) and getattr(p.graph_retriever, "conn", None)
            else {"mode": "snapshot_fallback", "available": False}
        )
        cache_status = (
            p.cache.ping()
            if getattr(p, "cache", None) is not None and hasattr(p.cache, "ping")
            else (p.cache.stats() if getattr(p, "cache", None) is not None else {"backend": "disabled"})
        )
        ready = doc_count > 0
        payload = {
            "status": "ready" if ready else "not_ready",
            "ready": ready,
            "app_env": get_app_env(),
            "checks": {
                "vector_store": {"ok": doc_count > 0, "indexed_chunks": doc_count},
                "llm": {"configured": p.llm is not None, "model": getattr(p.llm, "model", None)},
                "graph": graph_status,
                "cache": cache_status,
                "rate_limiter": rate_limiter.status(),
                "active_jobs": job_queue.active_count(),
                "active_queries": state["active_queries"],
                "max_concurrent_queries": state["max_concurrent_queries"],
                "rejected_busy": state["rejected_busy"],
            },
        }
        if not ready:
            raise HTTPException(status_code=503, detail=payload)
        return payload

    @api.get("/health")
    async def health() -> Dict[str, Any]:
        p = _get_pipeline()
        doc_count = p.vector_store.document_count if p.vector_store else 0
        return {
            "status": "shutting_down" if state["shutting_down"] else "ok",
            "app_env": get_app_env(),
            "indexed_chunks": doc_count,
            "chunking_strategy": p.chunking_strategy,
            "corpus_fingerprint": p.get_corpus_fingerprint(),
            "cache": p.cache.stats() if p.cache else {"enabled": False},
            "rate_limiter": rate_limiter.status(),
            "active_jobs": job_queue.active_count(),
            "active_queries": state["active_queries"],
            "max_concurrent_queries": state["max_concurrent_queries"],
            "rejected_busy": state["rejected_busy"],
            "observability": p.logger.get_summary() if p.logger else {"enabled": False},
        }

    @api.post("/query")
    async def query_endpoint(req: QueryRequest, request: Request) -> Dict[str, Any]:
        p = _get_pipeline()
        try:
            cleaned_q, norm_mode, norm_k, cfg = _build_query_retrieval_config(p, req)
        except RAGValidationError as exc:
            raise HTTPException(status_code=422, detail=exc.to_dict())

        key_scope = getattr(request.state, "key_authorized_patient_ids", None)
        try:
            eff_acl = resolve_effective_authorized_patients(req.authorized_patient_ids, key_scope)
        except PermissionError as exc:
            raise HTTPException(
                status_code=403,
                detail={"error": "TENANT_SCOPE_FORBIDDEN", "message": str(exc)},
            )

        q_sem = _get_query_semaphore()
        try:
            await asyncio.wait_for(q_sem.acquire(), timeout=state["query_queue_timeout_s"])
        except asyncio.TimeoutError:
            state["rejected_busy"] += 1
            raise HTTPException(
                status_code=503,
                detail={
                    "error": "SERVER_BUSY",
                    "message": (
                        f"Server busy: concurrent query limit ({state['max_concurrent_queries']}) "
                        "reached. Retry shortly."
                    ),
                },
                headers={"Retry-After": "1"},
            )

        state["active_queries"] += 1
        try:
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
                authorized_patient_ids=eff_acl,
                require_human_review=req.require_human_review,
                inference_tier=req.inference_tier,
                temperature=req.temperature,
                max_tokens=req.max_tokens,
                seed=req.seed,
            )
        finally:
            state["active_queries"] = max(0, state["active_queries"] - 1)
            q_sem.release()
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
            "security_guard": result.get("security_guard"),
            "indirect_injections_sanitized": result.get("indirect_injections_sanitized", 0),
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

    @api.post("/query/stream")
    async def query_stream_endpoint(req: QueryRequest, request: Request):
        """SSE streaming endpoint (`text/event-stream`) emitting `metadata`, `token`, and `done` events."""
        p = _get_pipeline()
        try:
            cleaned_q, norm_mode, norm_k, cfg = _build_query_retrieval_config(p, req)
        except RAGValidationError as exc:
            raise HTTPException(status_code=422, detail=exc.to_dict())

        key_scope = getattr(request.state, "key_authorized_patient_ids", None)
        try:
            eff_acl = resolve_effective_authorized_patients(req.authorized_patient_ids, key_scope)
        except PermissionError as exc:
            raise HTTPException(
                status_code=403,
                detail={"error": "TENANT_SCOPE_FORBIDDEN", "message": str(exc)},
            )

        q_sem = _get_query_semaphore()
        try:
            await asyncio.wait_for(q_sem.acquire(), timeout=state["query_queue_timeout_s"])
        except asyncio.TimeoutError:
            state["rejected_busy"] += 1
            raise HTTPException(
                status_code=503,
                detail={
                    "error": "SERVER_BUSY",
                    "message": (
                        f"Server busy: concurrent query limit ({state['max_concurrent_queries']}) "
                        "reached. Retry shortly."
                    ),
                },
                headers={"Retry-After": "1"},
            )

        state["active_queries"] += 1

        async def _sse_gen():
            loop = asyncio.get_running_loop()
            ev_q: asyncio.Queue = asyncio.Queue()
            cancel_ev = threading.Event()
            _sentinel = object()

            def _producer():
                try:
                    for ev_name, payload in p.stream_query_events(
                        query=cleaned_q,
                        mode=norm_mode,
                        top_k=norm_k,
                        use_rewriter=req.use_rewriter,
                        use_multi_query=req.use_multi_query,
                        use_reranker=req.use_reranker,
                        use_hyde=req.use_hyde,
                        config=cfg,
                        authorized_patient_ids=eff_acl,
                        thread_id=req.thread_id,
                        inference_tier=req.inference_tier,
                        temperature=req.temperature,
                        max_tokens=req.max_tokens,
                        seed=req.seed,
                        use_cache=req.use_cache,
                    ):
                        if cancel_ev.is_set():
                            break
                        loop.call_soon_threadsafe(ev_q.put_nowait, (ev_name, payload))
                except Exception as exc:
                    if not cancel_ev.is_set():
                        err_pl = {"error": f"{type(exc).__name__}"}
                        loop.call_soon_threadsafe(ev_q.put_nowait, ("error", err_pl))
                finally:
                    loop.call_soon_threadsafe(ev_q.put_nowait, _sentinel)

            fut = loop.run_in_executor(None, _producer)
            try:
                while True:
                    if await request.is_disconnected():
                        cancel_ev.set()
                        break
                    item = await ev_q.get()
                    if item is _sentinel:
                        break
                    ev_name, payload = item
                    yield f"event: {ev_name}\ndata: {json.dumps(payload, ensure_ascii=False)}\n\n"
            finally:
                cancel_ev.set()
                try:
                    await fut
                except Exception:
                    pass
                state["active_queries"] = max(0, state["active_queries"] - 1)
                q_sem.release()

        return StreamingResponse(_sse_gen(), media_type="text/event-stream")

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
    async def ingest_endpoint(req: IngestRequest, request: Request) -> Dict[str, Any]:
        _enforce_destructive_write_hitl(req, request)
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

    @api.post("/ingest/async", status_code=202)
    async def ingest_async_endpoint(req: IngestRequest, request: Request) -> Dict[str, Any]:
        _enforce_destructive_write_hitl(req, request)
        p = _get_pipeline()
        bp: BatchDocumentProcessor = state["batch_processor"]
        idem_key = (
            req.idempotency_key
            or request.headers.get("x-idempotency-key")
            or request.headers.get("idempotency-key")
        )
        try:
            job = job_queue.submit_ingest(
                pipeline=p,
                batch_processor=bp,
                paths=req.paths,
                chunking_strategy=req.chunking_strategy,
                reset_index=req.reset_index,
                batch_size=req.batch_size,
                idempotency_key=idem_key,
            )
            return job
        except RuntimeError as exc:
            raise HTTPException(status_code=503, detail=str(exc))

    @api.post("/export/report")
    async def export_report_endpoint(req: ExportReportRequest) -> Dict[str, Any]:
        """Backend-enforced HITL gate: clinical report export requires an approved checkpoint."""
        p = _get_pipeline()
        ckpt = await asyncio.to_thread(p.multi_agent.get_checkpoint_state, req.thread_id)
        approval = ckpt.get("approval_status", "not_required")
        summary = (ckpt.get("reviewed_summary") or "").strip()
        if approval != "approved" or not summary:
            raise HTTPException(
                status_code=403,
                detail={
                    "error": "HITL_EXPORT_BLOCKED",
                    "thread_id": req.thread_id,
                    "approval_status": approval,
                    "message": (
                        "Clinical report export requires explicit clinician approval via POST /review "
                        "after running with require_human_review=true."
                    ),
                },
            )
        return {
            "status": "exported",
            "thread_id": req.thread_id,
            "approval_status": approval,
            "reviewed_summary": summary,
            "format": req.format,
            "disclaimer": "Informational AI draft approved during human-in-the-loop review.",
        }

    @api.get("/jobs/{job_id}")
    async def get_job_status(job_id: str) -> Dict[str, Any]:
        job = job_queue.get_job(job_id)
        if job is None:
            raise HTTPException(status_code=404, detail=f"Job '{job_id}' not found.")
        return job

    @api.get("/jobs")
    async def list_jobs(limit: int = 20) -> Dict[str, Any]:
        if limit < 1 or limit > 100:
            raise HTTPException(status_code=422, detail="limit must be between 1 and 100")
        return {
            "jobs": job_queue.list_jobs(limit=limit),
            "active_jobs": job_queue.active_count(),
        }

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

    @api.post("/feedback")
    async def submit_feedback(req: FeedbackRequest) -> Dict[str, Any]:
        """Store anonymized, PHI-scrubbed helpfulness feedback for real-user testing."""
        fb = feedback_logger.record(
            helpful=req.helpful,
            view_mode=req.view_mode,
            retrieval_mode=req.retrieval_mode,
            mode_used=req.mode_used,
            latency_ms=req.latency_ms,
            comment=req.comment,
            session_id=req.session_id,
        )
        analytics_store.record(
            event_type="feedback",
            session_id=req.session_id,
            rating="helpful" if req.helpful else "not_helpful",
            retrieval_mode=req.retrieval_mode,
            mode_used=req.mode_used,
            view_mode=req.view_mode,
            latency_ms=req.latency_ms,
        )
        return {"status": "recorded", "feedback": fb, "summary": feedback_logger.summarize()}

    @api.get("/feedback/summary")
    async def feedback_summary() -> Dict[str, Any]:
        return feedback_logger.summarize()

    @api.post("/events")
    async def log_ui_event(req: AnalyticsEventRequest) -> Dict[str, Any]:
        """Record lightweight, PHI-free frontend usage telemetry."""
        try:
            evt = analytics_store.record(
                event_type=req.event_type,
                session_id=req.session_id,
                tab=req.tab,
                retrieval_mode=req.retrieval_mode,
                mode_used=req.mode_used,
                view_mode=req.view_mode,
                latency_ms=req.latency_ms,
                ttft_ms=req.ttft_ms,
                abstained=req.abstained,
                sample_target=req.sample_target,
                file_type=req.file_type,
                chunks_added=req.chunks_added,
                rating=req.rating,
            )
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc))
        return {"status": "recorded", "event": evt}

    @api.get("/admin/analytics")
    async def admin_analytics(request: Request, limit: int = 50) -> Dict[str, Any]:
        """Return aggregated anonymous product analytics behind fail-closed `X-Admin-Key` auth."""
        import hmac

        presented = request.headers.get("x-admin-key", "").strip()
        if not presented:
            raise HTTPException(
                status_code=401,
                detail={"error": "ADMIN_UNAUTHORIZED", "message": "Missing X-Admin-Key header."},
            )
        expected = (
            admin_key
            if admin_key is not None
            else os.getenv("ADMIN_DASHBOARD_KEY", "")
        ).strip()
        if not expected:
            raise HTTPException(
                status_code=403,
                detail={
                    "error": "ADMIN_DISABLED",
                    "message": "ADMIN_DASHBOARD_KEY is not configured on the backend.",
                },
            )
        if not hmac.compare_digest(presented, expected):
            raise HTTPException(
                status_code=403,
                detail={"error": "ADMIN_FORBIDDEN", "message": "Invalid X-Admin-Key."},
            )
        return analytics_store.summarize(recent_limit=limit)

    @api.post("/ingest/text")
    async def ingest_text_endpoint(req: TextIngestRequest, request: Request) -> Dict[str, Any]:
        """Ingest plain-text or Markdown clinical content uploaded from browser UI."""
        if req.reset_index and state["require_hitl_for_writes"]:
            hdr_ok = request.headers.get("x-hitl-approved", "").strip().lower() in ("1", "true", "yes")
            if not (req.confirm_destructive or hdr_ok):
                raise HTTPException(
                    status_code=409,
                    detail={
                        "error": "HITL_APPROVAL_REQUIRED",
                        "message": (
                            "Destructive index reset (reset_index=true) requires explicit "
                            "confirm_destructive=true or X-HITL-Approved: true."
                        ),
                    },
                )
        safe_name = os.path.basename(req.filename.strip()) or "uploaded_note.txt"
        ext = os.path.splitext(safe_name)[-1].lower() or ".txt"
        if ext not in (".txt", ".md"):
            safe_name = f"{safe_name}.txt"
        p = _get_pipeline()
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_path = os.path.join(tmp_dir, safe_name)
            with open(tmp_path, "w", encoding="utf-8") as fh:
                fh.write(req.content)
            chunks, parent_store = await asyncio.to_thread(p.chunk_path, tmp_path, req.chunking_strategy)
            for c in chunks:
                c["source"] = safe_name
            added = await asyncio.to_thread(
                p.ingest_chunks,
                chunks,
                parent_store or None,
                req.reset_index,
                True,
            )
        return {
            "status": "ingested",
            "filename": safe_name,
            "chunks_submitted": len(chunks),
            "chunks_added": len(added),
            "indexed_chunks": p.vector_store.document_count if p.vector_store else 0,
        }

    @api.post("/ingest/upload")
    async def ingest_upload_endpoint(
        file: UploadFile = File(...),
        chunking_strategy: str = Form("fixed"),
    ) -> Dict[str, Any]:
        """Accept browser .pdf/.md/.txt/.docx file uploads cleanly without local server paths."""
        safe_name = os.path.basename((file.filename or "document.txt").strip()) or "document.txt"
        ext = os.path.splitext(safe_name)[-1].lower()
        if ext not in (".pdf", ".txt", ".md", ".docx"):
            raise HTTPException(
                status_code=422,
                detail="Unsupported file type. Please upload PDF, Markdown (.md), TXT, or DOCX.",
            )
        raw_bytes = await file.read()
        if not raw_bytes:
            raise HTTPException(status_code=422, detail="Uploaded file is empty.")
        if len(raw_bytes) > 5 * 1024 * 1024:
            raise HTTPException(status_code=413, detail="Uploaded file exceeds 5 MB limit.")

        p = _get_pipeline()
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_path = os.path.join(tmp_dir, safe_name)
            with open(tmp_path, "wb") as fh:
                fh.write(raw_bytes)
            chunks, parent_store = await asyncio.to_thread(p.chunk_path, tmp_path, chunking_strategy)
            for c in chunks:
                c["source"] = safe_name
            added = await asyncio.to_thread(
                p.ingest_chunks,
                chunks,
                parent_store or None,
                False,
                True,
            )
        return {
            "status": "ingested",
            "filename": safe_name,
            "chunks_submitted": len(chunks),
            "chunks_added": len(added),
            "indexed_chunks": p.vector_store.document_count if p.vector_store else 0,
        }

    return api


app = create_app()
