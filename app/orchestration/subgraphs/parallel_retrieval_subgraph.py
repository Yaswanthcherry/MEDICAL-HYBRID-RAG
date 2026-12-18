"""
Reusable Fan-Out / Fan-In Parallel Retrieval Subgraph (Day 13).

Compiles a standalone LangGraph `StateGraph`:
  START -> `fan_out_retrieve` (concurrent ThreadPoolExecutor execution across
            Dense Semantic Worker, BM25 Exact/Keyword Worker, and optional Graph Worker)
        -> `aggregate_evidence` (fan-in deduplication by `(document_id, section, text_hash)`,
            RRF fusion + Cross-Encoder reranking, patient-ID isolation, latency telemetry)
        -> END

Supports per-branch fault tolerance (`max_retries = 1` per branch): if one worker
fails (e.g., transient Graph/Neo4j outage), `node_errors` logs the failure and
healthy branches still supply grounded clinical chunks.
"""
from __future__ import annotations

import hashlib
import operator
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Annotated, Any, Dict, List, Optional, Tuple, TypedDict

from langgraph.graph import END, START, StateGraph

from graph.graph_retriever import GraphRetriever
from orchestration.contracts import build_envelope
from tools.retrieval_tools import bm25_search_tool, graph_search_tool, vector_search_tool


def _chunk_dedup_tuple(doc: Dict[str, Any]) -> Tuple[str, str, str]:
    """Deterministic key `(document_id, section, text_hash)` requested by Day 13 spec."""
    doc_id = str(doc.get("document_id") or "").strip().upper()
    section = str(doc.get("section") or "").strip()
    raw_txt = (doc.get("original_text") or doc.get("text") or "").strip()
    text_hash = hashlib.sha256(raw_txt.encode("utf-8")).hexdigest()[:16]
    return (doc_id, section, text_hash)


class ParallelRetrievalState(TypedDict, total=False):
    question: str
    patient_id: str
    patient_ids: List[str]
    authorized_patient_ids: List[str]
    task_type: str
    top_k: int
    rrf_k: int
    correlation_id: str
    parallel_branch_results: Annotated[List[Dict[str, Any]], operator.add]
    retrieved_documents: List[Dict[str, Any]]
    branch_latencies_ms: Dict[str, float]
    parallel_wall_ms: float
    node_errors: List[Dict[str, Any]]
    tools_used: List[str]
    agent_messages: List[Dict[str, Any]]
    contract_violations: List[Dict[str, Any]]


class ParallelRetrievalSubgraph:
    """Fan-out / fan-in concurrent retrieval subgraph with branch fault isolation."""

    def __init__(
        self,
        pipeline,
        max_branch_retries: int = 1,
        max_workers: int = 3,
    ):
        self.pipeline = pipeline
        self.max_branch_retries = min(1, max(0, int(max_branch_retries)))
        self.max_workers = max(2, int(max_workers))
        self._graph_analyzer = GraphRetriever()
        self.graph = self._compile()

    def _run_branch_with_retry(
        self,
        branch_name: str,
        fn,
    ) -> Dict[str, Any]:
        """Run a branch worker with bounded retry (`max_branch_retries=1`) & exception isolation."""
        t0 = time.perf_counter()
        last_exc: Optional[Exception] = None
        attempts = 0
        for attempt in range(self.max_branch_retries + 1):
            attempts = attempt + 1
            try:
                docs = fn()
                latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
                return {
                    "branch": branch_name,
                    "status": "ok",
                    "attempts": attempts,
                    "latency_ms": latency_ms,
                    "documents": docs,
                    "error": None,
                }
            except Exception as exc:
                last_exc = exc

        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return {
            "branch": branch_name,
            "status": "error_degraded",
            "attempts": attempts,
            "latency_ms": latency_ms,
            "documents": [],
            "error": {
                "branch": branch_name,
                "node": f"branch_{branch_name}",
                "attempts": attempts,
                "error_type": type(last_exc).__name__ if last_exc else "UnknownError",
                "message": str(last_exc) if last_exc else "Unknown branch failure",
                "recovered": True,
            },
        }

    def _dense_worker(
        self,
        question: str,
        patient_id: Optional[str],
        authorized_pids: List[str],
        top_k: int,
    ) -> List[Dict[str, Any]]:
        if len(authorized_pids) >= 2:
            collected: List[Dict[str, Any]] = []
            for pid in authorized_pids:
                collected.extend(
                    vector_search_tool(
                        self.pipeline,
                        query=f"{pid} {question}",
                        top_k=max(3, top_k // len(authorized_pids) + 1),
                        patient_id=pid,
                    )
                )
            return collected
        return vector_search_tool(
            self.pipeline,
            query=question,
            top_k=max(6, top_k),
            patient_id=patient_id,
        )

    def _bm25_worker(
        self,
        question: str,
        patient_id: Optional[str],
        authorized_pids: List[str],
        top_k: int,
    ) -> List[Dict[str, Any]]:
        if len(authorized_pids) >= 2:
            collected: List[Dict[str, Any]] = []
            for pid in authorized_pids:
                collected.extend(
                    bm25_search_tool(
                        self.pipeline,
                        query=f"{pid} {question}",
                        top_k=max(3, top_k // len(authorized_pids) + 1),
                        patient_id=pid,
                    )
                )
            return collected
        return bm25_search_tool(
            self.pipeline,
            query=question,
            top_k=max(6, top_k),
            patient_id=patient_id,
        )

    def _graph_worker(
        self,
        question: str,
        patient_id: Optional[str],
    ) -> List[Dict[str, Any]]:
        res = graph_search_tool(
            self.pipeline,
            query=question,
            patient_id=patient_id,
        )
        return list(res.get("graph_documents", [])) if res.get("triggered") else []

    def _fan_out_retrieve(self, state: ParallelRetrievalState) -> Dict[str, Any]:
        """Dispatch Dense, BM25, and conditional Graph workers concurrently."""
        t_wall0 = time.perf_counter()
        question = state.get("question", "")
        single_pid = (state.get("patient_id") or "").strip().upper() or None
        authorized_pids = [p.strip().upper() for p in (state.get("patient_ids") or []) if p]
        task_type = state.get("task_type", "single_patient_lookup")
        top_k = int(state.get("top_k", 5))

        g_intent = self._graph_analyzer.analyze_query(question)
        should_run_graph = bool(
            authorized_pids
            or g_intent.get("should_use_graph")
            or task_type in ("multi_patient_comparison", "graph_relationship")
        )

        branch_results: List[Dict[str, Any]] = []
        with ThreadPoolExecutor(max_workers=self.max_workers) as pool:
            f_dense = pool.submit(
                self._run_branch_with_retry,
                "dense",
                lambda: self._dense_worker(question, single_pid, authorized_pids, top_k),
            )
            f_bm25 = pool.submit(
                self._run_branch_with_retry,
                "bm25",
                lambda: self._bm25_worker(question, single_pid, authorized_pids, top_k),
            )
            futures = [f_dense, f_bm25]

            if should_run_graph:
                f_graph = pool.submit(
                    self._run_branch_with_retry,
                    "graph",
                    lambda: self._graph_worker(question, single_pid),
                )
                futures.append(f_graph)

            for fut in futures:
                branch_results.append(fut.result())

        parallel_wall_ms = round((time.perf_counter() - t_wall0) * 1000.0, 2)
        return {
            "parallel_branch_results": branch_results,
            "parallel_wall_ms": parallel_wall_ms,
        }

    def _aggregate_evidence(self, state: ParallelRetrievalState) -> Dict[str, Any]:
        """Fan-in aggregator: deduplicate, fuse scores (RRF + Rerank), and preserve isolation."""
        t_agg0 = time.perf_counter()
        question = state.get("question", "")
        branch_results = list(state.get("parallel_branch_results") or [])
        rrf_k = int(state.get("rrf_k", 60))
        top_k = int(state.get("top_k", 5))
        authorized_pids = [p.strip().upper() for p in (state.get("patient_ids") or []) if p]

        branch_latencies: Dict[str, float] = {}
        node_errors: List[Dict[str, Any]] = []
        tools_used: List[str] = []

        # Collect ranked non-graph text lists for RRF fusion and graph docs separately
        rrf_scores: Dict[Tuple[str, str, str], float] = {}
        doc_map: Dict[Tuple[str, str, str], Dict[str, Any]] = {}
        branch_hits: Dict[Tuple[str, str, str], List[str]] = {}
        graph_docs: List[Dict[str, Any]] = []
        seen_graph = set()

        for br in branch_results:
            bname = br.get("branch", "unknown")
            branch_latencies[bname] = float(br.get("latency_ms", 0.0))
            if br.get("error"):
                node_errors.append(br["error"])
            if br.get("status") == "ok" and br.get("documents"):
                tools_used.append(f"{bname}_worker")

            if bname == "graph":
                for gd in br.get("documents", []):
                    gkey = _chunk_dedup_tuple(gd)
                    if gkey not in seen_graph:
                        seen_graph.add(gkey)
                        item = dict(gd)
                        item["matched_branches"] = ["graph"]
                        graph_docs.append(item)
                continue

            seen_in_branch = set()
            for rank_idx, doc in enumerate(br.get("documents", [])):
                dkey = _chunk_dedup_tuple(doc)
                if dkey in seen_in_branch:
                    continue
                seen_in_branch.add(dkey)
                rrf_scores[dkey] = rrf_scores.get(dkey, 0.0) + 1.0 / (rrf_k + rank_idx + 1)
                if dkey not in doc_map:
                    doc_map[dkey] = dict(doc)
                branch_hits.setdefault(dkey, []).append(bname)

        ranked_keys = sorted(rrf_scores.items(), key=lambda x: x[1], reverse=True)
        max_possible_rrf = 2.0 / (rrf_k + 1)
        fused_text_docs: List[Dict[str, Any]] = []
        for rank_i, (dkey, score) in enumerate(ranked_keys, 1):
            item = dict(doc_map[dkey])
            item["rrf_score"] = round(score, 5)
            item["rrf_norm_score"] = round(min(1.0, score / max_possible_rrf), 5)
            item["rrf_rank"] = rank_i
            item["matched_branches"] = branch_hits.get(dkey, [])
            item["relevance_score"] = item["rrf_norm_score"]
            item["relevance_scale"] = "rrf_norm"
            fused_text_docs.append(item)

        # Single unified Cross-Encoder reranking across deduplicated candidates
        reranker = getattr(self.pipeline, "reranker", None)
        rerank_target = max(top_k, len(authorized_pids) * 3, 6)
        if reranker is not None and fused_text_docs:
            candidate_pool = fused_text_docs[: max(rerank_target * 2, 12)]
            reranked_text = reranker.rerank(question, candidate_pool, top_k=rerank_target)
            for d in reranked_text:
                if d.get("rerank_prob") is not None:
                    d["relevance_score"] = round(float(d["rerank_prob"]), 5)
                    d["relevance_scale"] = "rerank_prob"
        else:
            reranked_text = fused_text_docs[:rerank_target]

        # Enforce balanced entity coverage for multi-patient comparison (ensure all authorized_pids stay represented)
        if len(authorized_pids) >= 2 and fused_text_docs:
            present_pids = {str(d.get("document_id", "")).strip().upper() for d in reranked_text}
            missing_pids = [p for p in authorized_pids if p not in present_pids]
            if missing_pids:
                extra = [
                    d for d in fused_text_docs
                    if str(d.get("document_id", "")).strip().upper() in missing_pids
                ]
                reranked_text = reranked_text + extra[: len(missing_pids) * 2]

        # Keep Knowledge Graph chunk ahead of / alongside reranked prose when triggered cleanly
        # (unless task is purely verifying single-patient gap where prose chunks carry exact limitation)
        combined = graph_docs + reranked_text
        if authorized_pids and graph_docs:
            # Verify graph doc is scoped cleanly to authorized_pids
            auth_set = set(authorized_pids)
            filtered_combined = []
            for d in combined:
                raw_did = str(d.get("document_id", "")).strip().upper()
                c_pids = {p.strip() for p in raw_did.split(",") if p.strip().startswith("SYN-")}
                if c_pids and not c_pids.issubset(auth_set):
                    continue
                filtered_combined.append(d)
            combined = filtered_combined

        agg_ms = round((time.perf_counter() - t_agg0) * 1000.0, 2)
        fanout_wall_ms = round(float(state.get("parallel_wall_ms", 0.0)), 2)
        branch_latencies["fanout_wall"] = fanout_wall_ms
        branch_latencies["aggregate_rerank"] = agg_ms

        final_docs = combined[: max(top_k + len(graph_docs), len(authorized_pids) * 3 + 1)]
        corr_id = state.get("correlation_id") or None
        auth_scope = list(state.get("authorized_patient_ids") or [])
        worker_envelopes: List[Dict[str, Any]] = []
        violations: List[Dict[str, Any]] = []

        for br in branch_results:
            bname = br.get("branch", "unknown")
            b_docs = list(br.get("documents", []))
            b_err = [br["error"]] if br.get("error") else []
            b_status = "failed" if br.get("error") and not b_docs else ("partial" if br.get("error") else "ok")
            b_conf = 0.0 if b_status == "failed" else (max((float(d.get("relevance_score", 0.7) or 0.7) for d in b_docs), default=0.5))
            env, vlist = build_envelope(
                agent_name=f"ParallelWorker::{bname}",
                task_id=f"branch_{bname}",
                status=b_status,  # type: ignore[arg-type]
                result={
                    "branch": bname,
                    "doc_count": len(b_docs),
                    "latency_ms": float(br.get("latency_ms", 0.0)),
                },
                evidence=b_docs,
                errors=b_err,
                confidence=min(1.0, max(0.0, b_conf)),
                correlation_id=corr_id,
                authorized_patient_ids=auth_scope,
            )
            if env is not None:
                worker_envelopes.append(env)
            violations.extend(vlist)

        agg_status = "failed" if not final_docs and node_errors else ("partial" if node_errors else "ok")
        agg_conf = max((float(d.get("relevance_score", 0.0) or 0.0) for d in final_docs), default=0.0)
        if node_errors and agg_conf > 0.0:
            agg_conf = max(0.1, round(agg_conf * 0.85, 4))
        agg_env, agg_viols = build_envelope(
            agent_name="ParallelRetrievalSubgraph",
            task_id="aggregate_evidence",
            status=agg_status,  # type: ignore[arg-type]
            result={
                "tools_used": list(dict.fromkeys(tools_used)),
                "fanout_wall_ms": fanout_wall_ms,
                "doc_count": len(final_docs),
                "degraded_branches": [e.get("branch") for e in node_errors],
            },
            evidence=final_docs,
            errors=node_errors,
            confidence=min(1.0, max(0.0, agg_conf)),
            correlation_id=corr_id,
            authorized_patient_ids=auth_scope,
        )
        if agg_env is not None:
            worker_envelopes.append(agg_env)
        violations.extend(agg_viols)

        return {
            "retrieved_documents": final_docs,
            "branch_latencies_ms": branch_latencies,
            "parallel_wall_ms": fanout_wall_ms,
            "node_errors": node_errors,
            "tools_used": list(dict.fromkeys(tools_used)),
            "agent_messages": worker_envelopes,
            "contract_violations": violations,
        }

    def _compile(self):
        sg = StateGraph(ParallelRetrievalState)
        sg.add_node("fan_out_retrieve", self._fan_out_retrieve)
        sg.add_node("aggregate_evidence", self._aggregate_evidence)
        sg.add_edge(START, "fan_out_retrieve")
        sg.add_edge("fan_out_retrieve", "aggregate_evidence")
        sg.add_edge("aggregate_evidence", END)
        return sg.compile()

    def run(
        self,
        question: str,
        patient_id: str = "",
        patient_ids: Optional[List[str]] = None,
        authorized_patient_ids: Optional[List[str]] = None,
        task_type: str = "single_patient_lookup",
        top_k: int = 5,
        rrf_k: int = 60,
        correlation_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Invoke Fan-Out / Fan-In parallel retrieval subgraph."""
        return self.graph.invoke({
            "question": question,
            "patient_id": patient_id,
            "patient_ids": list(patient_ids or []),
            "authorized_patient_ids": list(authorized_patient_ids or []),
            "task_type": task_type,
            "top_k": int(top_k),
            "rrf_k": int(rrf_k),
            "correlation_id": correlation_id or "",
            "parallel_branch_results": [],
        })
