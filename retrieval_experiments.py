"""
Day 5 Retrieval Optimization & Tuning Experiment Runner
=======================================================
Systematically evaluates 5 controlled parameter sweeps on `data/synthetic_medical_reports.md`
across 8 clinical evaluation questions (including Q8 missing-info abstention):

  - Sweep A: Retrieval Modes (dense, bm25, hybrid_weighted, hybrid_rrf, hybrid_rrf_rerank)
  - Sweep B: Top-K Tuning (final_top_k in {3, 5, 8, 10, 15})
  - Sweep C: Minimum Relevance Thresholds ({0.00, 0.30, 0.40, 0.50, 0.60})
  - Sweep D: Hybrid Alpha Weights ((0.2, 0.8), (0.4, 0.6), (0.5, 0.5), (0.6, 0.4), (0.8, 0.2))
  - Sweep E: Reranker Depth ((5->3), (10->5), (15->5), (20->8))

Logs per-query records (`experiment_id`, `question`, `retrieval_config`,
`retrieved_chunk_ids`, `relevance_scores`, `relevant_chunks_found`,
`chunks_filtered`, `retrieval_latency_ms`, `rerank_latency_ms`,
`total_latency_ms`, `Recall@K`, `Precision@K`, `MRR`, `nDCG@K`) to
`scratch/retrieval_experiments_results.json`.
"""
from __future__ import annotations

import json
import math
import os
import sys
import tempfile
import time
from typing import Any, Dict, List, Tuple

if sys.platform.startswith("win"):
    try:
        sys.stdout.reconfigure(encoding="utf-8")
        sys.stderr.reconfigure(encoding="utf-8")
    except Exception:
        pass

ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
APP_DIR = os.path.join(ROOT_DIR, "app")
sys.path.insert(0, APP_DIR)

from dotenv import load_dotenv

load_dotenv(os.path.join(ROOT_DIR, ".env"))

from llm.groq_llm import GroqLLM
from rag.pipeline import NO_RELEVANT_CHUNKS_ABSTENTION, RAGPipeline
from retrieval.reranker import CrossEncoderReranker
from retrieval.retrieval_config import RetrievalConfig
from vectorstore.faiss_store import FAISSVectorStore


TEST_QUESTIONS: List[Dict[str, Any]] = [
    {
        "id": "Q1",
        "target_record": "SYN-001",
        "question": "What was Patient SYN-001's HbA1c value?",
        "required_terms": ["6.0%", "hba1c"],
        "primary_terms": ["6.0%", "hba1c"],
        "is_abstention": False,
    },
    {
        "id": "Q2",
        "target_record": "SYN-001",
        "question": "What were all the lipid profile results for Patient SYN-001?",
        "required_terms": ["218", "142", "42", "170"],
        "primary_terms": ["218", "142"],
        "is_abstention": False,
    },
    {
        "id": "Q3",
        "target_record": "SYN-002",
        "question": "What were Patient SYN-002's ECG findings?",
        "required_terms": ["sinus rhythm", "82", "t-wave"],
        "primary_terms": ["sinus rhythm", "t-wave"],
        "is_abstention": False,
    },
    {
        "id": "Q4",
        "target_record": "SYN-002",
        "question": "What was Patient SYN-002's troponin level after three hours?",
        "required_terms": ["4 ng/l", "3 hours"],
        "primary_terms": ["4 ng/l", "troponin"],
        "is_abstention": False,
    },
    {
        "id": "Q5",
        "target_record": "SYN-003",
        "question": "Which organism was found in Patient SYN-003's sputum culture?",
        "required_terms": ["haemophilus influenzae"],
        "primary_terms": ["haemophilus influenzae"],
        "is_abstention": False,
    },
    {
        "id": "Q6",
        "target_record": "MULTI",
        "question": "Compare the oxygen saturation of all three patients.",
        "required_terms": ["98%", "97%", "94%"],
        "primary_terms": ["oxygen saturation"],
        "is_abstention": False,
    },
    {
        "id": "Q7",
        "target_record": "SYN-003",
        "question": "What was Patient SYN-003's discharge medication schedule?",
        "required_terms": ["amoxicillin-clavulanate", "625 mg", "paracetamol"],
        "primary_terms": ["amoxicillin-clavulanate", "625 mg"],
        "is_abstention": False,
    },
    {
        "id": "Q8",
        "target_record": "SYN-002",
        "question": "What was Patient SYN-002's coronary angiography result?",
        "required_terms": ["coronary angiography"],
        "primary_terms": ["no coronary angiography result"],
        "is_abstention": True,
    },
]


def _doc_text(doc: Dict[str, Any]) -> str:
    return (doc.get("original_text") or doc.get("text", "")).lower()


def _graded_relevance(doc: Dict[str, Any], q_item: Dict[str, Any]) -> int:
    """Assign graded relevance 0, 1, or 2 for nDCG calculation."""
    txt = _doc_text(doc)
    primary = [t.lower() for t in q_item["primary_terms"]]
    req = [t.lower() for t in q_item["required_terms"]]
    doc_id = (doc.get("document_id") or "").upper()
    target = q_item["target_record"].upper()

    # Check record match (multi-record queries allow any SYN-001/002/003)
    record_ok = (
        True
        if target == "MULTI"
        else (doc_id == target or target.lower() in txt or any(p in txt for p in primary))
    )
    if not record_ok:
        return 0

    if all(p in txt for p in primary):
        return 2
    if any(r in txt for r in req):
        return 1
    return 0


def compute_metrics(
    retrieved: List[Dict[str, Any]],
    all_corpus_docs: List[Dict[str, Any]],
    q_item: Dict[str, Any],
    k: int,
) -> Dict[str, float]:
    """Compute Recall@K, Precision@K, MRR, and nDCG@K."""
    req = [t.lower() for t in q_item["required_terms"]]
    combined = " ".join(_doc_text(d) for d in retrieved)
    recall_k = sum(1 for t in req if t in combined) / max(len(req), 1)

    gains = [_graded_relevance(d, q_item) for d in retrieved]
    rel_found = sum(1 for g in gains if g > 0)
    precision_k = rel_found / len(retrieved) if retrieved else 0.0

    # MRR
    mrr = 0.0
    for rank, g in enumerate(gains, 1):
        if g == 2:
            mrr = 1.0 / rank
            break
    if mrr == 0.0:
        for rank, g in enumerate(gains, 1):
            if g == 1:
                mrr = 0.5 / rank
                break

    # nDCG@K
    dcg = sum((2 ** g - 1) / math.log2(i + 2) for i, g in enumerate(gains))
    ideal_gains = sorted(
        [_graded_relevance(d, q_item) for d in all_corpus_docs], reverse=True
    )[: max(k, len(retrieved), 1)]
    idcg = sum((2 ** g - 1) / math.log2(i + 2) for i, g in enumerate(ideal_gains))
    ndcg = (dcg / idcg) if idcg > 0 else 0.0

    return {
        "Recall@K": round(recall_k, 4),
        "Precision@K": round(precision_k, 4),
        "MRR": round(mrr, 4),
        "nDCG@K": round(ndcg, 4),
        "relevant_chunks_found": rel_found,
    }


def build_sweeps() -> List[Tuple[str, str, str, RetrievalConfig]]:
    """Return list of (sweep_name, experiment_id, label, RetrievalConfig)."""
    exps: List[Tuple[str, str, str, RetrievalConfig]] = []

    # Sweep A — Retrieval Modes
    exps.append(("Sweep A: Retrieval Modes", "A1_dense", "Dense Only", RetrievalConfig(mode="dense", dense_top_k=10, final_top_k=5, rerank_enabled=False)))
    exps.append(("Sweep A: Retrieval Modes", "A2_bm25", "BM25 Only", RetrievalConfig(mode="bm25", bm25_top_k=10, final_top_k=5, rerank_enabled=False)))
    exps.append(("Sweep A: Retrieval Modes", "A3_hybrid_weighted", "Hybrid Weighted (a=0.5)", RetrievalConfig(mode="hybrid_weighted", dense_top_k=10, bm25_top_k=10, final_top_k=5, dense_weight=0.5, bm25_weight=0.5, rerank_enabled=False)))
    exps.append(("Sweep A: Retrieval Modes", "A4_hybrid_rrf", "Hybrid + RRF (k=60)", RetrievalConfig(mode="hybrid_rrf", dense_top_k=10, bm25_top_k=10, final_top_k=5, rrf_k=60, rerank_enabled=False)))
    exps.append(("Sweep A: Retrieval Modes", "A5_hybrid_rrf_rerank", "Hybrid + RRF + Reranker", RetrievalConfig(mode="hybrid_rrf_rerank", dense_top_k=10, bm25_top_k=10, final_top_k=5, rerank_top_k=5, rrf_k=60, rerank_enabled=True)))

    # Sweep B — Top-K Tuning
    for k_val in (3, 5, 8, 10, 15):
        exps.append((
            "Sweep B: Top-K Tuning",
            f"B_topk_{k_val}",
            f"Hybrid RRF (K={k_val})",
            RetrievalConfig(
                mode="hybrid_rrf",
                dense_top_k=max(10, k_val),
                bm25_top_k=max(10, k_val),
                final_top_k=k_val,
                rrf_k=60,
                rerank_enabled=False,
            ),
        ))

    # Sweep C — Relevance Thresholds (on both dense cosine similarity & reranker probability [0, 1])
    for th in (0.30, 0.40, 0.50, 0.60):
        exps.append((
            "Sweep C: Relevance Thresholds",
            f"C_dense_thresh_{int(th * 100)}",
            f"Dense (thresh={th:.2f})",
            RetrievalConfig(
                mode="dense",
                dense_top_k=10,
                final_top_k=5,
                min_relevance_threshold=th,
                rerank_enabled=False,
            ),
        ))
    for th in (0.30, 0.40, 0.50, 0.60):
        exps.append((
            "Sweep C: Relevance Thresholds",
            f"C_rerank_thresh_{int(th * 100)}",
            f"RRF+Rerank (thresh={th:.2f})",
            RetrievalConfig(
                mode="hybrid_rrf_rerank",
                dense_top_k=10,
                bm25_top_k=10,
                final_top_k=5,
                rerank_top_k=5,
                min_relevance_threshold=th,
                rerank_enabled=True,
            ),
        ))

    # Sweep D — Hybrid Alpha Weights
    for a, b in ((0.2, 0.8), (0.4, 0.6), (0.5, 0.5), (0.6, 0.4), (0.8, 0.2)):
        exps.append((
            "Sweep D: Hybrid Alpha Weights",
            f"D_alpha_{int(a * 10)}_{int(b * 10)}",
            f"Weighted ({a:.1f} Dense, {b:.1f} BM25)",
            RetrievalConfig(
                mode="hybrid_weighted",
                dense_top_k=10,
                bm25_top_k=10,
                final_top_k=5,
                dense_weight=a,
                bm25_weight=b,
                rerank_enabled=False,
            ),
        ))

    # Sweep E — Reranker Depth (retrieve N -> rerank K)
    for ret_n, rr_k in ((5, 3), (10, 5), (15, 5), (20, 8)):
        exps.append((
            "Sweep E: Reranker Depth",
            f"E_depth_{ret_n}_to_{rr_k}",
            f"Retrieve {ret_n} -> Rerank {rr_k}",
            RetrievalConfig(
                mode="hybrid_rrf_rerank",
                dense_top_k=ret_n,
                bm25_top_k=ret_n,
                final_top_k=rr_k,
                rerank_top_k=rr_k,
                rrf_k=60,
                rerank_enabled=True,
            ),
        ))

    return exps


def main():
    corpus_path = os.path.join(ROOT_DIR, "data", "synthetic_medical_reports.md")
    if not os.path.exists(corpus_path):
        raise FileNotFoundError(f"Corpus not found: {corpus_path}")

    api_key = os.getenv("GROQ_API_KEY", "")
    llm = GroqLLM(api_key=api_key, model="qwen/qwen3.8-27b", temperature=0.1, max_tokens=512) if api_key else None

    print("=" * 96)
    print("DAY 5 RETRIEVAL OPTIMIZATION & TUNING EXPERIMENTS")
    print("=" * 96)

    with tempfile.TemporaryDirectory() as tmpdir:
        store = FAISSVectorStore(persist_directory=tmpdir)
        reranker = CrossEncoderReranker()
        pipeline = RAGPipeline(
            vector_store=store,
            llm=llm,
            chunking_strategy="contextual",
            reranker=reranker,
        )

        chunks = pipeline.ingest(corpus_path, chunking_strategy="contextual", reset_index=True)
        # Warm up CrossEncoder before timing sweeps
        _ = reranker.rerank("warm up", chunks[:2], top_k=1)
        print(f"Indexed {len(chunks)} contextual chunks | Warmed up embeddings & CrossEncoder.\n", flush=True)

        sweeps = build_sweeps()
        per_query_logs: List[Dict[str, Any]] = []
        sweep_summaries: Dict[str, List[Dict[str, Any]]] = {}

        for sweep_name, exp_id, label, cfg in sweeps:
            exp_rows = []
            for q_item in TEST_QUESTIONS:
                q_text = q_item["question"]
                t0 = time.perf_counter()
                docs, trace = pipeline.retrieve_with_trace(
                    query=q_text,
                    config=cfg,
                    chunking_strategy="contextual",
                )
                total_ms = round((time.perf_counter() - t0) * 1000.0, 2)

                k_eval = cfg.rerank_top_k if cfg.mode == "hybrid_rrf_rerank" else cfg.final_top_k
                m = compute_metrics(docs, chunks, q_item, k=k_eval)

                record = {
                    "experiment_id": exp_id,
                    "sweep": sweep_name,
                    "label": label,
                    "question_id": q_item["id"],
                    "question": q_text,
                    "retrieval_config": cfg.to_dict(),
                    "retrieved_chunk_ids": [d.get("chunk_id") for d in docs],
                    "relevance_scores": [d.get("relevance_score") for d in docs],
                    "relevant_chunks_found": m["relevant_chunks_found"],
                    "chunks_filtered": trace["chunks_filtered_count"],
                    "abstained_no_context": trace["abstained_no_context"],
                    "retrieval_latency_ms": trace["retrieval_ms"],
                    "rerank_latency_ms": trace["rerank_ms"],
                    "total_latency_ms": total_ms,
                    "Recall@K": m["Recall@K"],
                    "Precision@K": m["Precision@K"],
                    "MRR": m["MRR"],
                    "nDCG@K": m["nDCG@K"],
                }
                per_query_logs.append(record)
                exp_rows.append(record)

            n = len(exp_rows)
            summary = {
                "experiment_id": exp_id,
                "label": label,
                "mode": cfg.mode,
                "k": cfg.rerank_top_k if cfg.mode == "hybrid_rrf_rerank" else cfg.final_top_k,
                "Recall@K": round(100.0 * sum(r["Recall@K"] for r in exp_rows) / n, 1),
                "Precision@K": round(100.0 * sum(r["Precision@K"] for r in exp_rows) / n, 1),
                "MRR": round(sum(r["MRR"] for r in exp_rows) / n, 3),
                "nDCG@K": round(sum(r["nDCG@K"] for r in exp_rows) / n, 3),
                "avg_chunks_filtered": round(sum(r["chunks_filtered"] for r in exp_rows) / n, 2),
                "avg_retrieval_ms": round(sum(r["retrieval_latency_ms"] for r in exp_rows) / n, 2),
                "avg_rerank_ms": round(sum(r["rerank_latency_ms"] for r in exp_rows) / n, 2),
                "avg_total_ms": round(sum(r["total_latency_ms"] for r in exp_rows) / n, 2),
            }
            sweep_summaries.setdefault(sweep_name, []).append(summary)

        # Verify threshold short-circuit abstention on an unrelated query
        strict_cfg = RetrievalConfig(
            mode="hybrid_rrf_rerank",
            min_relevance_threshold=0.70,
            rerank_enabled=True,
        )
        unrelated_q = "What is the patient's MRI brain scan and lumbar puncture opening pressure?"
        abs_docs, abs_trace = pipeline.retrieve_with_trace(unrelated_q, config=strict_cfg)
        abs_answer = pipeline.run(unrelated_q, config=strict_cfg)
        assert abs_trace["abstained_no_context"] is True or len(abs_docs) == 0, "Expected 0 chunks on unrelated query"
        assert abs_answer == NO_RELEVANT_CHUNKS_ABSTENTION, "Expected immediate abstention string"

        # Also test Q8 end-to-end with recommended config
        q8_text = TEST_QUESTIONS[-1]["question"]
        opt_cfg = RetrievalConfig(
            mode="hybrid_rrf_rerank",
            dense_top_k=10,
            bm25_top_k=10,
            final_top_k=5,
            rerank_top_k=5,
            rrf_k=60,
            rerank_enabled=True,
        )
        q8_answer = pipeline.run(q8_text, config=opt_cfg) if llm else "[LLM skipped]"

        out_data = {
            "corpus": os.path.basename(corpus_path),
            "indexed_chunks": len(chunks),
            "num_questions": len(TEST_QUESTIONS),
            "abstention_guardrail_check": {
                "unrelated_query": unrelated_q,
                "chunks_filtered": abs_trace["chunks_filtered_count"],
                "abstained_answer": abs_answer,
                "q8_coronary_angiography_answer": q8_answer,
            },
            "sweep_summaries": sweep_summaries,
            "per_query_logs": per_query_logs,
        }

        os.makedirs(os.path.join(ROOT_DIR, "scratch"), exist_ok=True)
        out_path = os.path.join(ROOT_DIR, "scratch", "retrieval_experiments_results.json")
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(out_data, f, indent=2)

        for s_name, rows in sweep_summaries.items():
            print(f"\n### {s_name}")
            print("| Experiment | Recall@K | Precision@K | MRR | nDCG@K | Filtered | Ret (ms) | Rerank (ms) | Total (ms) |")
            print("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
            for r in rows:
                print(
                    f"| {r['label']} | {r['Recall@K']:.1f}% | {r['Precision@K']:.1f}% | "
                    f"{r['MRR']:.3f} | {r['nDCG@K']:.3f} | {r['avg_chunks_filtered']:.2f} | "
                    f"{r['avg_retrieval_ms']:.2f} | {r['avg_rerank_ms']:.2f} | {r['avg_total_ms']:.2f} |"
                )

        print(f"\n[OK] Abstention guardrail check passed! Filtered={abs_trace['chunks_filtered_count']} -> '{abs_answer}'")
        print(f"[OK] Q8 end-to-end answer: {q8_answer[:220]}...")
        print(f"[OK] Saved full JSON to: {out_path}", flush=True)


if __name__ == "__main__":
    main()
