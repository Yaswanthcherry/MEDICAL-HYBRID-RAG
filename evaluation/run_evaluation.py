"""
Day 6 RAG Evaluation CLI Runner
================================
Loads `evaluation/evaluation_dataset.json`, executes:
  1. Retrieval-Only Configuration Comparison (Dense, BM25, Hybrid Weighted,
     Hybrid + RRF, Hybrid + RRF + Reranker)
  2. End-to-End RAGAS + Groundedness Evaluation (with abstention checks & latency)

Exports full structured JSON to `evaluation/evaluation_results.json`.

Usage:
    python evaluation/run_evaluation.py
    python evaluation/run_evaluation.py --no-ragas
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
import time

if sys.platform.startswith("win"):
    try:
        sys.stdout.reconfigure(encoding="utf-8")
        sys.stderr.reconfigure(encoding="utf-8")
    except Exception:
        pass

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
APP_DIR = os.path.join(ROOT_DIR, "app")
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)
if APP_DIR not in sys.path:
    sys.path.insert(0, APP_DIR)

from dotenv import load_dotenv

load_dotenv(os.path.join(ROOT_DIR, ".env"))

from llm.groq_llm import GroqLLM
from rag.pipeline import RAGPipeline
from retrieval.reranker import CrossEncoderReranker
from retrieval.retrieval_config import RetrievalConfig
from vectorstore.faiss_store import FAISSVectorStore

from evaluation.rag_evaluator import RAGEvaluator
from evaluation.retrieval_metrics import compare_retrieval_configs


def main():
    parser = argparse.ArgumentParser(description="Run Day 6 Medical Hybrid RAG Evaluation")
    parser.add_argument(
        "--dataset",
        default=os.path.join(ROOT_DIR, "evaluation", "evaluation_dataset.json"),
        help="Path to evaluation dataset JSON",
    )
    parser.add_argument(
        "--corpus",
        default=os.path.join(ROOT_DIR, "data", "synthetic_medical_reports.md"),
        help="Path to corpus file or directory",
    )
    parser.add_argument(
        "--output",
        default=os.path.join(ROOT_DIR, "evaluation", "evaluation_results.json"),
        help="Path to write evaluation results JSON",
    )
    parser.add_argument(
        "--chunking",
        default="contextual",
        choices=["fixed", "parent_child", "contextual", "semantic"],
        help="Chunking strategy to use (default: contextual)",
    )
    parser.add_argument(
        "--no-ragas",
        action="store_true",
        help="Skip live RAGAS LLM judge calls and use fast deterministic + embedding scoring",
    )
    parser.add_argument(
        "--cache",
        action="store_true",
        help="Enable Day 7 SemanticCache on RAGPipeline during end-to-end evaluation",
    )
    args = parser.parse_args()

    with open(args.dataset, "r", encoding="utf-8") as f:
        dataset = json.load(f)

    api_key = os.getenv("GROQ_API_KEY", "")
    if not api_key:
        raise RuntimeError("GROQ_API_KEY is required in .env to run evaluation/run_evaluation.py")

    print("=" * 96)
    print("DAY 6 RAG EVALUATION FRAMEWORK — MEDICAL HYBRID RAG")
    print("=" * 96)
    print(f"Dataset : {args.dataset} ({len(dataset)} questions)")
    print(f"Corpus  : {args.corpus}")
    print(f"Chunking: {args.chunking} | RAGAS Enabled: {not args.no_ragas}\n", flush=True)

    with tempfile.TemporaryDirectory() as tmpdir:
        store = FAISSVectorStore(persist_directory=tmpdir)
        llm = GroqLLM(api_key=api_key, model="qwen/qwen3.8-27b", temperature=0.1, max_tokens=512)
        reranker = CrossEncoderReranker()
        cache = None
        if args.cache:
            from cache.semantic_cache import SemanticCache
            cache = SemanticCache(embed_fn=store._embed, similarity_threshold=0.90)

        pipeline = RAGPipeline(
            vector_store=store,
            llm=llm,
            chunking_strategy=args.chunking,
            reranker=reranker,
            cache=cache,
        )

        chunks = pipeline.ingest(args.corpus, chunking_strategy=args.chunking, reset_index=True)
        _ = reranker.rerank("warm up", chunks[:2], top_k=1)
        print(f"[OK] Indexed {len(chunks)} chunks | Warmed up SentenceTransformer & CrossEncoder.\n", flush=True)

        # ── Part 1: Retrieval-Only Configuration Comparison ────────────────────
        print("-" * 96)
        print("PART 1: RETRIEVAL-ONLY CONFIGURATION COMPARISON (Isolated from Generation)")
        print("-" * 96, flush=True)
        retrieval_comparison = compare_retrieval_configs(
            pipeline=pipeline,
            dataset=dataset,
            chunking_strategy=args.chunking,
        )
        print("| Configuration | Recall@5 | Precision@5 | MRR | nDCG@5 | Ctx Prec | Ret (ms) | Rerank (ms) | Total (ms) |")
        print("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
        for row in retrieval_comparison:
            print(
                f"| {row['config_name']} | {row['recall_at_k']*100:.1f}% | "
                f"{row['precision_at_k']*100:.1f}% | {row['mrr']:.3f} | {row['ndcg_at_k']:.3f} | "
                f"{row['context_precision']*100:.1f}% | {row['avg_retrieval_ms']:.2f} | "
                f"{row['avg_rerank_ms']:.2f} | {row['avg_total_ms']:.2f} |"
            )

        # ── Part 2: End-to-End RAGAS + Groundedness Evaluation ───────────────
        print("\n" + "-" * 96)
        print("PART 2: END-TO-END RAGAS & GROUNDEDNESS EVALUATION (Optimal Hybrid RRF + Reranker)")
        print("-" * 96, flush=True)
        optimal_cfg = RetrievalConfig(
            mode="hybrid_rrf_rerank",
            dense_top_k=15,
            bm25_top_k=15,
            final_top_k=5,
            rerank_top_k=5,
            rrf_k=60,
            rerank_enabled=True,
        )
        evaluator = RAGEvaluator(
            pipeline=pipeline,
            retrieval_config=optimal_cfg,
            chunking_strategy=args.chunking,
            use_ragas=not args.no_ragas,
            api_key=api_key,
            judge_model="openai/gpt-oss-20b",
            use_cache=args.cache,
        )
        e2e_report = evaluator.evaluate_dataset(dataset, verbose=True)

        full_output = {
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
            "corpus": os.path.basename(args.corpus),
            "indexed_chunks": len(chunks),
            "chunking_strategy": args.chunking,
            "ragas_enabled": not args.no_ragas,
            "cache_enabled": args.cache,
            "cache_stats": cache.stats() if cache is not None else None,
            "retrieval_comparison": retrieval_comparison,
            "end_to_end": e2e_report,
        }

        os.makedirs(os.path.dirname(args.output), exist_ok=True)
        with open(args.output, "w", encoding="utf-8") as f:
            json.dump(full_output, f, indent=2)

        s = e2e_report["summary"]
        print("\n" + "=" * 96)
        print("AGGREGATE END-TO-END SUMMARY")
        print("=" * 96)
        print(f"Total Questions         : {s['total_questions']} ({s['answerable_count']} answer / {s['abstention_count']} abstain)")
        print(f"Overall Pass Rate       : {s['overall_pass_rate_pct']:.1f}%")
        print(f"Answerable Accuracy     : {s['answerable_accuracy_pct']:.1f}%")
        print(f"Abstention Accuracy     : {s['abstention_accuracy_pct']:.1f}%")
        print(f"Recall@5 / MRR / nDCG@5 : {s['avg_recall_at_k']:.3f} / {s['avg_mrr']:.3f} / {s['avg_ndcg_at_k']:.3f}")
        print(f"Faithfulness            : {s['avg_faithfulness']:.3f} (RAGAS scored: {s['ragas_samples_scored']['faithfulness']}/{s['total_questions']})")
        print(f"Answer Relevancy        : {s['avg_answer_relevancy']:.3f} (RAGAS scored: {s['ragas_samples_scored']['answer_relevancy']}/{s['total_questions']})")
        print(f"Context Precision       : {s['avg_context_precision']:.3f} (RAGAS scored: {s['ragas_samples_scored']['context_precision']}/{s['total_questions']})")
        print(f"Context Recall          : {s['avg_context_recall']:.3f} (RAGAS scored: {s['ragas_samples_scored']['context_recall']}/{s['total_questions']})")
        print(f"Avg Latency (ms)        : ret={s['avg_retrieval_ms']:.1f} | rerank={s['avg_rerank_ms']:.1f} | llm={s['avg_llm_ms']:.1f} | total={s['avg_total_ms']:.1f}")
        print(f"\n[OK] Results written to: {args.output}", flush=True)


if __name__ == "__main__":
    main()
