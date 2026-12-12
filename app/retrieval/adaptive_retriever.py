"""
Adaptive RAG Controller (Day 8).

Combines:
1. QueryRouter -> classifies queries into ("general", "medical_record", "multi_hop", "unknown")
2. Route-specific retrieval strategy:
   - "general"        -> bypass vector/BM25 retrieval (retrieval_skipped=True), answer concisely
   - "medical_record" -> Hybrid + RRF + Reranker + CorrectiveRetriever
   - "multi_hop"      -> MultiQueryRetriever + expanded pool + RRF + Reranker + CorrectiveRetriever
   - "unknown"        -> Hybrid + RRF + Reranker + CorrectiveRetriever (strict abstention gate)
3. CorrectiveRetriever (max_retries=1) -> calibrated evidence check + single rewrite retry + safe abstention
"""
from __future__ import annotations

import time
from typing import Any, Dict, List, Optional, Tuple

from rag.prompt import build_prompt
from routing.query_router import QueryRouter, RoutingDecision
from retrieval.corrective_retriever import CorrectiveRetriever, RetrievalEvaluator
from retrieval.query_rewriter import QueryRewriter
from retrieval.retrieval_config import RetrievalConfig

GENERAL_KNOWLEDGE_PROMPT = (
    "You are a helpful AI engineering & medical-informatics assistant. "
    "Answer the following general conceptual question concisely and accurately. "
    "Do not invent specific patient clinical records.\n\n"
    "Question: {query}\n"
    "Answer:"
)

ADAPTIVE_ABSTENTION_FALLBACK = (
    "I don't have enough relevant information in the indexed documents "
    "to answer this question confidently."
)


class AdaptiveRetriever:
    """Adaptive + Corrective RAG orchestrator bound to RAGPipeline components."""

    def __init__(
        self,
        pipeline=None,
        router: Optional[QueryRouter] = None,
        corrective_retriever: Optional[CorrectiveRetriever] = None,
        evaluator: Optional[RetrievalEvaluator] = None,
        max_retries: int = 1,
    ):
        self.pipeline = pipeline
        llm = getattr(pipeline, "llm", None) if pipeline is not None else None
        rewriter = getattr(pipeline, "query_rewriter", None) if pipeline is not None else QueryRewriter(llm=llm)

        self.router = router or QueryRouter(llm=llm, use_llm_fallback=True)
        self.evaluator = evaluator or RetrievalEvaluator()
        self.corrective = corrective_retriever or CorrectiveRetriever(
            evaluator=self.evaluator,
            query_rewriter=rewriter,
            max_retries=min(1, max(0, int(max_retries))),
        )

    def _sync_components(self):
        if self.pipeline is None:
            return
        if hasattr(self.pipeline, "_sync_llm"):
            self.pipeline._sync_llm()
        self.router.llm = self.pipeline.llm
        self.corrective.query_rewriter = self.pipeline.query_rewriter

    def _build_strategy_retriever(
        self,
        route: str,
        target_entities: List[str],
        top_k: int,
        config: RetrievalConfig,
    ):
        """Return retrieve_fn(query_text, broaden: bool) tailored for *route*."""
        p = self.pipeline
        active_strategy = getattr(p, "chunking_strategy", "fixed")

        def _retrieve_fn(q_text: str, broaden: bool) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
            # On multi_hop or corrective broaden retries, expand candidate pool & sub-query coverage
            if route == "multi_hop":
                eff_k = max(top_k + (4 if broaden else 3), 8)
                eff_cfg = RetrievalConfig(
                    mode="hybrid_rrf_rerank",
                    dense_top_k=max(config.dense_top_k, 16 if broaden else 14),
                    bm25_top_k=max(config.bm25_top_k, 16 if broaden else 14),
                    final_top_k=eff_k,
                    dense_weight=config.dense_weight,
                    bm25_weight=config.bm25_weight,
                    rrf_k=config.rrf_k,
                    min_relevance_threshold=None,
                    rerank_enabled=True,
                    rerank_top_k=eff_k,
                )
                docs, trace = p.retrieve_with_trace(
                    query=q_text,
                    top_k=eff_k,
                    mode="hybrid_rrf_rerank",
                    use_rewriter=False,
                    use_multi_query=True,
                    use_reranker=True,
                    use_hyde=False,
                    chunking_strategy=active_strategy,
                    config=eff_cfg,
                )
                # If multiple entities were requested, ensure each entity gets direct candidate representation
                if len(target_entities) >= 2:
                    covered = {
                        ent
                        for ent in target_entities
                        if any(
                            ent.lower() in f"{d.get('enriched_text', '')} {d.get('text', '')} {d.get('document_id', '')}".lower()
                            for d in docs
                        )
                    }
                    missing = [ent for ent in target_entities if ent not in covered]
                    if missing and broaden:
                        extra_docs: List[Dict[str, Any]] = []
                        seen = {d.get("chunk_id") or d.get("text", "")[:120] for d in docs}
                        for ent in missing:
                            ent_docs, _ = p.retrieve_with_trace(
                                query=f"{ent} {q_text}",
                                top_k=3,
                                mode="hybrid_rrf_rerank",
                                use_rewriter=False,
                                use_multi_query=False,
                                use_reranker=True,
                                chunking_strategy=active_strategy,
                            )
                            for ed in ent_docs:
                                key = ed.get("chunk_id") or ed.get("text", "")[:120]
                                if key not in seen:
                                    seen.add(key)
                                    extra_docs.append(ed)
                        docs = docs + extra_docs
                return docs, trace

            # "medical_record" or "unknown": targeted Hybrid + RRF + Reranker
            eff_k = max(top_k + (3 if broaden else 0), 5)
            eff_cfg = RetrievalConfig(
                mode="hybrid_rrf_rerank",
                dense_top_k=max(config.dense_top_k, 15 if broaden else 10),
                bm25_top_k=max(config.bm25_top_k, 15 if broaden else 10),
                final_top_k=eff_k,
                dense_weight=config.dense_weight,
                bm25_weight=config.bm25_weight,
                rrf_k=config.rrf_k,
                min_relevance_threshold=None,
                rerank_enabled=True,
                rerank_top_k=eff_k,
            )
            return p.retrieve_with_trace(
                query=q_text,
                top_k=eff_k,
                mode="hybrid_rrf_rerank",
                use_rewriter=False,
                use_multi_query=broaden,
                use_reranker=True,
                use_hyde=False,
                chunking_strategy=active_strategy,
                config=eff_cfg,
            )

        return _retrieve_fn

    @staticmethod
    def build_abstention_message(
        query: str,
        final_eval: Dict[str, Any],
        limitation_chunks: List[Dict[str, Any]],
    ) -> str:
        """Build a clean, non-hallucinated abstention reply grounded in eval status."""
        if final_eval.get("undocumented_topic_detected"):
            return (
                f"{ADAPTIVE_ABSTENTION_FALLBACK} "
                "The retrieved patient record explicitly indicates that this clinical information "
                "is not documented or not present in the available report (no result recorded)."
            )
        missing = final_eval.get("missing_aspects") or []
        detail = f" ({'; '.join(missing[:2])})" if missing else ""
        return f"{ADAPTIVE_ABSTENTION_FALLBACK}{detail}"

    @staticmethod
    def _chunk_preview(doc: Dict[str, Any]) -> Dict[str, Any]:
        return {
            "chunk_id": doc.get("chunk_id"),
            "document_id": doc.get("document_id"),
            "section": doc.get("section"),
            "relevance_score": doc.get("relevance_score"),
            "rerank_prob": doc.get("rerank_prob"),
            "text_preview": (doc.get("original_text") or doc.get("text", ""))[:180],
        }

    def plan_and_retrieve(
        self,
        query: str,
        top_k: Optional[int] = None,
        config: Optional[RetrievalConfig] = None,
        use_graph_rag: bool = False,
    ) -> Dict[str, Any]:
        """Route *query*, run route-appropriate retrieval + CRAG check, and return full trace."""
        t_start = time.perf_counter()
        self._sync_components()

        cfg = config or (self.pipeline.retrieval_config if self.pipeline else RetrievalConfig())
        resolved_k = top_k or cfg.final_top_k

        # 1. Routing
        t_r0 = time.perf_counter()
        decision: RoutingDecision = self.router.route(query)
        routing_ms = round((time.perf_counter() - t_r0) * 1000.0, 2)

        route = decision.route

        # 2. General route -> bypass clinical vector/BM25 retrieval completely
        if route == "general":
            total_ms = round((time.perf_counter() - t_start) * 1000.0, 2)
            trace = {
                "adaptive_rag": True,
                "original_query": query,
                "selected_route": route,
                "routing_confidence": decision.confidence,
                "routing_reason": decision.reason,
                "classifier_source": decision.classifier_source,
                "target_entities": [],
                "retrieval_strategy_used": "bypass_general_llm",
                "retrieval_skipped": True,
                "initial_chunks": [],
                "initial_chunk_count": 0,
                "initial_eval_status": "skipped",
                "initial_eval_reason": "General non-clinical query routed directly to LLM.",
                "corrective_triggered": False,
                "retry_count": 0,
                "rewritten_query": "",
                "final_chunks": [],
                "final_chunk_count": 0,
                "final_eval_status": "skipped",
                "final_eval_reason": "Retrieval bypassed on general route.",
                "should_abstain": False,
                "routing_ms": routing_ms,
                "retrieval_ms": 0.0,
                "evaluation_ms": 0.0,
                "corrective_ms": 0.0,
                "rewrite_ms": 0.0,
                "rerank_ms": 0.0,
                "llm_ms": 0.0,
                "total_ms": total_ms,
                "mode": "adaptive_general",
                "chunking_strategy": getattr(self.pipeline, "chunking_strategy", "fixed"),
            }
            if self.pipeline is not None:
                self.pipeline.last_trace = trace
            return {
                "route": route,
                "decision": decision.to_dict(),
                "retrieval_skipped": True,
                "should_abstain": False,
                "abstention_message": "",
                "prompt": GENERAL_KNOWLEDGE_PROMPT.format(query=query),
                "sources": [],
                "trace": trace,
            }

        # 3. Medical / Multi-Hop / Unknown routes -> Strategy Retrieval + Corrective RAG
        if route == "multi_hop":
            strategy_name = "multi_query_hybrid_rrf_rerank_crag"
        elif route == "medical_record":
            strategy_name = "hybrid_rrf_rerank_crag"
        else:
            strategy_name = "safe_hybrid_rrf_rerank_crag"

        retrieve_fn = self._build_strategy_retriever(
            route=route,
            target_entities=decision.target_entities,
            top_k=resolved_k,
            config=cfg,
        )
        crag = self.corrective.retrieve_and_verify(
            query=query,
            retrieve_fn=retrieve_fn,
            route=route,
            target_entities=decision.target_entities,
        )

        initial_eval_d = crag["initial_eval"].to_dict()
        final_eval_d = crag["final_eval"].to_dict()
        initial_chunks = crag["initial_chunks"]
        final_chunks = crag["final_chunks"]
        limitation_chunks = crag["retained_limitation_chunks"]
        should_abstain = crag["should_abstain"]

        # Display limitation chunks in UI citations when record explicitly states gap,
        # while NEVER sending weak/gap chunks for hallucination when should_abstain is True.
        citation_chunks = limitation_chunks if (should_abstain and limitation_chunks) else final_chunks

        graph_meta: Dict[str, Any] = {
            "graph_triggered": False,
            "graph_backend": None,
            "graph_facts": [],
            "graph_triples": [],
            "graph_cypher_count": 0,
            "graph_ms": 0.0,
        }
        if (
            use_graph_rag
            and not should_abstain
            and self.pipeline is not None
            and getattr(self.pipeline, "hybrid_graph_retriever", None) is not None
        ):
            citation_chunks, graph_meta = self.pipeline.hybrid_graph_retriever.merge_results(
                query=query,
                vector_chunks=citation_chunks,
                max_total_chunks=(resolved_k + 2),
            )
            final_chunks = citation_chunks

        prompt = "" if should_abstain else build_prompt(query, final_chunks)
        abstention_msg = (
            self.build_abstention_message(query, final_eval_d, limitation_chunks)
            if should_abstain
            else ""
        )

        # Sum rerank latency if reported by underlying traces
        init_rerank = float(crag["initial_meta"].get("rerank_ms", 0.0))
        final_rerank = float(crag["final_meta"].get("rerank_ms", 0.0)) if crag["corrective_triggered"] else 0.0
        total_ms = round((time.perf_counter() - t_start) * 1000.0, 2)

        trace = {
            "adaptive_rag": True,
            "original_query": query,
            "selected_route": route,
            "routing_confidence": decision.confidence,
            "routing_reason": decision.reason,
            "classifier_source": decision.classifier_source,
            "target_entities": decision.target_entities,
            "retrieval_strategy_used": strategy_name,
            "retrieval_skipped": False,
            "initial_chunks": [self._chunk_preview(d) for d in initial_chunks],
            "initial_chunk_count": len(initial_chunks),
            "initial_eval_status": initial_eval_d["status"],
            "initial_eval_reason": initial_eval_d["reason"],
            "initial_eval": initial_eval_d,
            "corrective_triggered": crag["corrective_triggered"],
            "retry_count": crag["retry_count"],
            "rewritten_query": crag["rewritten_query"],
            "use_rewriter": crag["corrective_triggered"],
            "use_multi_query": (route == "multi_hop") or crag["corrective_triggered"],
            "use_reranker": True,
            "use_graph_rag": bool(use_graph_rag),
            "graph_triggered": graph_meta["graph_triggered"],
            "graph_backend": graph_meta["graph_backend"],
            "graph_facts": graph_meta["graph_facts"],
            "graph_triples": graph_meta["graph_triples"],
            "graph_cypher_count": graph_meta["graph_cypher_count"],
            "graph_ms": graph_meta["graph_ms"],
            "final_chunks": [self._chunk_preview(d) for d in citation_chunks],
            "final_chunk_count": len(citation_chunks),
            "final_eval_status": final_eval_d["status"],
            "final_eval_reason": final_eval_d["reason"],
            "final_eval": final_eval_d,
            "should_abstain": should_abstain,
            "abstained_no_context": should_abstain,
            "routing_ms": routing_ms,
            "retrieval_ms": crag["retrieval_ms"],
            "evaluation_ms": crag["evaluation_ms"],
            "corrective_ms": crag["corrective_ms"],
            "rerank_ms": round(init_rerank + final_rerank, 2),
            "rewrite_ms": 0.0,
            "llm_ms": 0.0,
            "total_ms": total_ms,
            "mode": strategy_name,
            "chunking_strategy": getattr(self.pipeline, "chunking_strategy", "fixed"),
            "sub_queries": crag["final_meta"].get("sub_queries", []),
            "num_chunks": len(citation_chunks),
            "chunks_before_filter": len(initial_chunks),
            "chunks_filtered_count": max(0, len(initial_chunks) - len(final_chunks)) if should_abstain else 0,
            "score_scale": "calibrated_prob",
            "min_relevance_threshold": self.evaluator.incorrect_score_threshold,
        }
        if self.pipeline is not None:
            self.pipeline.last_trace = trace

        return {
            "route": route,
            "decision": decision.to_dict(),
            "retrieval_skipped": False,
            "should_abstain": should_abstain,
            "abstention_message": abstention_msg,
            "prompt": prompt,
            "sources": citation_chunks,
            "trace": trace,
        }

    def run(
        self,
        query: str,
        top_k: Optional[int] = None,
        config: Optional[RetrievalConfig] = None,
        use_graph_rag: bool = False,
    ) -> Dict[str, Any]:
        """Execute full Adaptive + Corrective RAG (Plan -> Retrieve/Verify -> Generate/Abstain)."""
        t0 = time.perf_counter()
        plan = self.plan_and_retrieve(
            query=query,
            top_k=top_k,
            config=config,
            use_graph_rag=use_graph_rag,
        )
        trace = plan["trace"]

        t_llm0 = time.perf_counter()
        if plan["should_abstain"]:
            answer = plan["abstention_message"]
            llm_ms = 0.0
        elif self.pipeline is not None and self.pipeline.llm is not None:
            answer = self.pipeline.generate(plan["prompt"])
            llm_ms = round((time.perf_counter() - t_llm0) * 1000.0, 2)
        else:
            answer = "[LLM not configured] Prompt ready:\n\n" + plan["prompt"]
            llm_ms = 0.0

        total_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        trace["llm_ms"] = llm_ms
        trace["total_ms"] = total_ms

        return {
            "answer": answer,
            "sources": plan["sources"],
            "trace": trace,
            "route": plan["route"],
            "should_abstain": plan["should_abstain"],
            "retrieval_skipped": plan["retrieval_skipped"],
        }
