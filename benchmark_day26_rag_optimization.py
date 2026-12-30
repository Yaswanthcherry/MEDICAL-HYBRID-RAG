"""
Day 26 Offline Advanced RAG Optimization Benchmark:
Compares Baseline (unfiltered fixed-K, no query expansion, unbounded context)
vs. Day 26 Optimized (pre-fusion metadata filters, deterministic medical abbreviation
expansion + SYN-XXX guard, batched reranking, and bounded context selection)
across SYN-001 to SYN-003 retrieval quality, cross-patient leak rate, prompt budget,
and latency.

Saves structured metrics to scratch/benchmark_day26_rag_optimization.json.
"""
from __future__ import annotations

import json
import os
import sys
import tempfile
import time
from typing import Any, Dict, List

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("TQDM_DISABLE", "1")

_ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
_APP_DIR = os.path.join(_ROOT_DIR, "app")
if _APP_DIR not in sys.path:
    sys.path.insert(0, _APP_DIR)
if _ROOT_DIR not in sys.path:
    sys.path.insert(0, _ROOT_DIR)

from cache.redis_cache import RedisSemanticCache  # noqa: E402
from monitoring.rag_logger import RAGObservabilityLogger  # noqa: E402
from observability.tracer import RequestTracer  # noqa: E402
from rag.pipeline import RAGPipeline  # noqa: E402
from rag.prompt import select_context_chunks  # noqa: E402
from retrieval.reranker import CrossEncoderReranker  # noqa: E402
from retrieval.retrieval_config import RetrievalConfig  # noqa: E402
from tests.conftest import (  # noqa: E402
    StubCrossEncoderModel,
    StubGroqLLM,
    deterministic_stub_embed,
)
from vectorstore.faiss_store import FAISSVectorStore  # noqa: E402


EVAL_CASES: List[Dict[str, Any]] = [
    {
        "id": "OPT-01",
        "description": "Abbreviation expansion (LFT -> ALT) with SYN-001 filter",
        "query": "What is SYN-001's LFT?",
        "expected_record": "SYN-001",
        "required_keywords": ["31 u/l", "alt"],
        "metadata_filter": {"patient_id": "SYN-001", "document_type": "preventive_assessment"},
    },
    {
        "id": "OPT-02",
        "description": "Abbreviation expansion (eGFR / kidney function) with date pre-filter",
        "query": "Check patient eGFR renal result in Feb 2026",
        "expected_record": "SYN-001",
        "required_keywords": ["96", "egfr"],
        "metadata_filter": {"date_from": "2026-02-01", "date_to": "2026-02-28"},
    },
    {
        "id": "OPT-03",
        "description": "Cardiology document_type pre-filter without SYN ID in query",
        "query": "What is the troponin and EF percentage?",
        "expected_record": "SYN-002",
        "required_keywords": ["58%", "troponin"],
        "metadata_filter": {"document_type": "cardiology_outpatient"},
    },
    {
        "id": "OPT-04",
        "description": "Abbreviation expansion (CXR + CBC + CRP) for SYN-003",
        "query": "What did SYN-003 CXR, CBC hemoglobin, and CRP show?",
        "expected_record": "SYN-003",
        "required_keywords": ["86 mg/l", "right lower"],
        "metadata_filter": {"patient_id": "SYN-003", "document_type": "respiratory_admission"},
    },
    {
        "id": "OPT-05",
        "description": "Respiratory date range pre-filter isolating SYN-003 SpO2",
        "query": "What was the admission SpO2 on room air?",
        "expected_record": "SYN-003",
        "required_keywords": ["94%"],
        "metadata_filter": {"date_from": "2026-04-01", "date_to": "2026-04-30"},
    },
    {
        "id": "OPT-06",
        "description": "Patient ACL scope isolation against SYN-002 lipid values",
        "query": "What are LDL and HDL lipid values?",
        "expected_record": "SYN-002",
        "required_keywords": ["151", "48"],
        "metadata_filter": {"patient_id": "SYN-002", "authorized_patient_ids": ["SYN-002"]},
    },
]


def _build_offline_pipeline(tmp_dir: str) -> RAGPipeline:
    store = FAISSVectorStore(persist_directory=os.path.join(tmp_dir, "faiss"))
    store._embed = deterministic_stub_embed  # type: ignore[method-assign]
    pipeline = RAGPipeline(
        vector_store=store,
        llm=StubGroqLLM(),
        reranker=CrossEncoderReranker(model=StubCrossEncoderModel(), batch_size=8),
        chunking_strategy="fixed",
        retrieval_config=RetrievalConfig(
            mode="hybrid_rrf_rerank",
            dense_top_k=10,
            bm25_top_k=10,
            final_top_k=5,
            rerank_top_k=5,
            rrf_k=60,
            rerank_enabled=True,
        ),
        cache=RedisSemanticCache(embed_fn=deterministic_stub_embed, redis_url=""),
        logger=RAGObservabilityLogger(log_path=os.path.join(tmp_dir, "logs", "rag_events.jsonl")),
        tracer=RequestTracer(log_path=os.path.join(tmp_dir, "logs", "medical_llmops.jsonl")),
    )
    corpus_path = os.path.join(_ROOT_DIR, "data", "synthetic_medical_reports.md")
    pipeline.ingest(corpus_path, chunking_strategy="fixed", reset_index=True)
    # Offline deterministic expansion mode
    pipeline.query_rewriter.llm = None
    return pipeline


def _evaluate_run(
    pipeline: RAGPipeline,
    *,
    use_prefilter: bool,
    use_rewriter: bool,
    use_reranker: bool,
    rerank_strategy: str,
    max_context_chars: int | None,
    score_dropoff: float | None,
    min_score: float | None,
) -> Dict[str, Any]:
    cfg = RetrievalConfig(
        mode="hybrid_rrf_rerank" if use_reranker else "hybrid_rrf",
        dense_top_k=10,
        bm25_top_k=10,
        final_top_k=5,
        rerank_top_k=5,
        rrf_k=60,
        rerank_enabled=use_reranker,
        rerank_strategy=rerank_strategy,
        rerank_batch_size=8,
        min_relevance_threshold=min_score,
        max_context_chars=max_context_chars,
        context_score_dropoff=score_dropoff,
    )

    recalls: List[float] = []
    mrrs: List[float] = []
    source_accs: List[float] = []
    leak_rates: List[float] = []
    ctx_chars_list: List[int] = []
    latencies: List[float] = []
    per_case: List[Dict[str, Any]] = []

    for case in EVAL_CASES:
        t0 = time.perf_counter()
        docs, _ = pipeline.retrieve_with_trace(
            query=case["query"],
            top_k=5,
            mode=cfg.mode,
            use_rewriter=use_rewriter,
            use_reranker=use_reranker,
            config=cfg,
            use_graph_rag=False,
            metadata_filter=case["metadata_filter"] if use_prefilter else None,
        )
        selected_docs, ctx_meta = select_context_chunks(
            docs,
            max_context_chars=max_context_chars,
            min_score=min_score,
            score_dropoff=score_dropoff,
        )
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        latencies.append(elapsed_ms)
        ctx_chars_list.append(int(ctx_meta["context_chars"]))

        exp_id = case["expected_record"]
        req_kws = case["required_keywords"]
        first_relevant_rank = None
        relevant_found = 0
        foreign_count = 0

        for idx, d in enumerate(selected_docs, 1):
            txt_low = str(d.get("original_text") or d.get("text") or "").lower()
            doc_rid = str(d.get("report_id") or d.get("document_id") or "").strip().upper()
            if doc_rid and doc_rid != exp_id:
                foreign_count += 1
            if (doc_rid == exp_id or not doc_rid) and any(kw in txt_low for kw in req_kws):
                relevant_found += 1
                if first_relevant_rank is None:
                    first_relevant_rank = idx

        recall_5 = 1.0 if relevant_found > 0 else 0.0
        mrr = (1.0 / first_relevant_rank) if first_relevant_rank is not None else 0.0
        src_acc = (
            sum(1 for d in selected_docs if str(d.get("report_id") or d.get("document_id") or "").upper() == exp_id)
            / max(1, len(selected_docs))
            if selected_docs
            else 0.0
        )
        leak_rate = (foreign_count / len(selected_docs)) if selected_docs else 0.0

        recalls.append(recall_5)
        mrrs.append(mrr)
        source_accs.append(src_acc)
        leak_rates.append(leak_rate)
        per_case.append({
            "id": case["id"],
            "recall_at_5": recall_5,
            "mrr": round(mrr, 4),
            "source_accuracy": round(src_acc, 4),
            "cross_patient_leak_rate": round(leak_rate, 4),
            "selected_chunks": len(selected_docs),
            "context_chars": ctx_meta["context_chars"],
            "latency_ms": elapsed_ms,
        })

    n = max(1, len(EVAL_CASES))
    return {
        "recall_at_5": round(sum(recalls) / n, 4),
        "mrr": round(sum(mrrs) / n, 4),
        "source_accuracy": round(sum(source_accs) / n, 4),
        "cross_patient_leak_rate": round(sum(leak_rates) / n, 4),
        "avg_context_chars": round(sum(ctx_chars_list) / n, 1),
        "avg_latency_ms": round(sum(latencies) / n, 2),
        "cases": per_case,
    }


def main() -> int:
    t_start = time.perf_counter()
    with tempfile.TemporaryDirectory() as tmp_dir:
        pipeline = _build_offline_pipeline(tmp_dir)

        baseline = _evaluate_run(
            pipeline,
            use_prefilter=False,
            use_rewriter=False,
            use_reranker=False,
            rerank_strategy="cross_encoder",
            max_context_chars=None,
            score_dropoff=None,
            min_score=None,
        )
        optimized_ce = _evaluate_run(
            pipeline,
            use_prefilter=True,
            use_rewriter=True,
            use_reranker=True,
            rerank_strategy="cross_encoder",
            max_context_chars=2800,
            score_dropoff=0.60,
            min_score=0.20,
        )
        optimized_meta = _evaluate_run(
            pipeline,
            use_prefilter=True,
            use_rewriter=True,
            use_reranker=True,
            rerank_strategy="metadata_aware",
            max_context_chars=2800,
            score_dropoff=0.60,
            min_score=0.20,
        )

    all_passed = (
        optimized_ce["recall_at_5"] > baseline["recall_at_5"]
        and optimized_ce["cross_patient_leak_rate"] == 0.0
        and optimized_ce["source_accuracy"] == 1.0
        and optimized_meta["recall_at_5"] == 1.0
        and optimized_meta["mrr"] > baseline["mrr"]
        and optimized_meta["cross_patient_leak_rate"] == 0.0
        and optimized_meta["source_accuracy"] == 1.0
        and optimized_ce["avg_context_chars"] < baseline["avg_context_chars"]
        and optimized_meta["avg_context_chars"] < baseline["avg_context_chars"]
    )

    summary = {
        "day": 26,
        "topic": "Advanced RAG Optimization",
        "offline_mode": True,
        "cases_evaluated": len(EVAL_CASES),
        "all_gates_passed": all_passed,
        "total_duration_ms": round((time.perf_counter() - t_start) * 1000.0, 2),
        "baseline_unfiltered_hybrid": baseline,
        "optimized_prefilter_cross_encoder": optimized_ce,
        "optimized_prefilter_metadata_reranker": optimized_meta,
    }

    out_path = os.path.join(_ROOT_DIR, "scratch", "benchmark_day26_rag_optimization.json")
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print(json.dumps({k: v for k, v in summary.items() if k != "cases"}, indent=2))
    return 0 if all_passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
