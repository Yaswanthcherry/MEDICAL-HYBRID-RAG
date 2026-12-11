"""
End-to-End RAG Evaluator Orchestrator (Day 6).

Sends every question in `evaluation_dataset.json` through `RAGPipeline`, captures
retrieved contexts, generated answers, retrieval metrics, RAGAS + groundedness
answer metrics, abstention pass/fail, and per-stage latency breakdowns.
"""
from __future__ import annotations

import time
from typing import Any, Dict, List, Optional

from rag.pipeline import NO_RELEVANT_CHUNKS_ABSTENTION, RAGPipeline
from rag.prompt import build_prompt
from retrieval.retrieval_config import RetrievalConfig

from evaluation.answer_metrics import AnswerEvaluator
from evaluation.retrieval_metrics import compute_retrieval_metrics


class RAGEvaluator:
    """Orchestrates end-to-end RAG evaluation on a ground-truth dataset."""

    def __init__(
        self,
        pipeline: RAGPipeline,
        retrieval_config: Optional[RetrievalConfig] = None,
        chunking_strategy: str = "contextual",
        use_ragas: bool = True,
        api_key: Optional[str] = None,
        judge_model: str = "openai/gpt-oss-20b",
        use_cache: bool = False,
    ):
        self.pipeline = pipeline
        self.retrieval_config = retrieval_config or RetrievalConfig(
            mode="hybrid_rrf_rerank",
            dense_top_k=15,
            bm25_top_k=15,
            final_top_k=5,
            rerank_top_k=5,
            rrf_k=60,
            rerank_enabled=True,
        )
        self.chunking_strategy = chunking_strategy
        self.use_cache = use_cache
        embed_fn = getattr(pipeline.vector_store, "_embed", None) if pipeline.vector_store else None
        self.answer_evaluator = AnswerEvaluator(
            use_ragas=use_ragas,
            api_key=api_key,
            model=judge_model,
            embed_fn=embed_fn,
        )

    def evaluate_dataset(
        self,
        dataset: List[Dict[str, Any]],
        verbose: bool = True,
    ) -> Dict[str, Any]:
        """Run end-to-end evaluation across all items in *dataset*."""
        corpus_docs = getattr(self.pipeline.vector_store, "_documents", []) or []
        k = (
            self.retrieval_config.rerank_top_k
            if self.retrieval_config.mode == "hybrid_rrf_rerank"
            else self.retrieval_config.final_top_k
        )

        per_question: List[Dict[str, Any]] = []
        for idx, item in enumerate(dataset, 1):
            question = item["question"]

            # 1. Retrieval + Generation (supports optional Day 7 Semantic Cache path)
            if self.use_cache and getattr(self.pipeline, "cache", None) is not None:
                details = self.pipeline.run_with_details(
                    query=question,
                    config=self.retrieval_config,
                    chunking_strategy=self.chunking_strategy,
                    use_cache=True,
                )
                docs = details["sources"]
                trace = details["trace"]
                generated_answer = details["answer"]
                llm_ms = float(trace.get("llm_ms", 0.0))
            else:
                docs, trace = self.pipeline.retrieve_with_trace(
                    query=question,
                    config=self.retrieval_config,
                    chunking_strategy=self.chunking_strategy,
                )
                t_llm0 = time.perf_counter()
                if not docs:
                    generated_answer = NO_RELEVANT_CHUNKS_ABSTENTION
                    llm_ms = 0.0
                else:
                    prompt = build_prompt(question, docs)
                    generated_answer = self.pipeline.generate(prompt)
                    llm_ms = round((time.perf_counter() - t_llm0) * 1000.0, 2)

            contexts = [
                (d.get("original_text") or d.get("text", "")).strip()
                for d in docs
            ]
            ret_metrics = compute_retrieval_metrics(docs, corpus_docs, item, k=k)

            retrieval_ms = float(trace.get("retrieval_ms", 0.0))
            rerank_ms = float(trace.get("rerank_ms", 0.0))
            total_ms = round(retrieval_ms + rerank_ms + llm_ms, 2)

            # 3. Answer + RAGAS evaluation
            ans_metrics = self.answer_evaluator.score_sample(
                item=item,
                answer=generated_answer,
                contexts=contexts,
                retrieval_metrics=ret_metrics,
            )

            record = {
                "id": item["id"],
                "category": item.get("category", "general"),
                "expected_behavior": item.get("expected_behavior", "answer"),
                "question": question,
                "ground_truth": item["ground_truth"],
                "generated_answer": generated_answer,
                "retrieved_chunk_ids": [d.get("chunk_id") for d in docs],
                "retrieved_contexts": contexts,
                "chunks_filtered": trace.get("chunks_filtered_count", 0),
                "retrieval_metrics": ret_metrics,
                "answer_metrics": ans_metrics,
                "latency_ms": {
                    "retrieval_ms": retrieval_ms,
                    "rerank_ms": rerank_ms,
                    "llm_ms": llm_ms,
                    "total_ms": total_ms,
                },
            }
            per_question.append(record)

            if verbose:
                status = "PASS" if ans_metrics["passed"] else "FAIL"
                print(
                    f"  [{status}] {item['id']} ({item.get('category'):<24}) | "
                    f"R@K={ret_metrics['recall_at_k']:.2f} MRR={ret_metrics['mrr']:.2f} "
                    f"Faith={ans_metrics['faithfulness']:.2f} Relv={ans_metrics['answer_relevancy']:.2f} "
                    f"Fact={ans_metrics['fact_correctness']:.2f} | "
                    f"ret={retrieval_ms:.1f}ms rr={rerank_ms:.1f}ms llm={llm_ms:.0f}ms",
                    flush=True,
                )

            time.sleep(0.35)

        # Aggregate metrics
        n = max(len(per_question), 1)
        answerable = [r for r in per_question if r["expected_behavior"] == "answer"]
        abstentions = [r for r in per_question if r["expected_behavior"] == "abstain"]

        def _avg(vals: List[float]) -> float:
            return round(sum(vals) / max(len(vals), 1), 4)

        ragas_f = [r["answer_metrics"]["ragas_faithfulness"] for r in per_question if r["answer_metrics"]["ragas_faithfulness"] is not None]
        ragas_ar = [r["answer_metrics"]["ragas_answer_relevancy"] for r in per_question if r["answer_metrics"]["ragas_answer_relevancy"] is not None]
        ragas_cp = [r["answer_metrics"]["ragas_context_precision"] for r in per_question if r["answer_metrics"]["ragas_context_precision"] is not None]
        ragas_cr = [r["answer_metrics"]["ragas_context_recall"] for r in per_question if r["answer_metrics"]["ragas_context_recall"] is not None]

        # Per-category summary
        categories: Dict[str, List[Dict[str, Any]]] = {}
        for r in per_question:
            categories.setdefault(r["category"], []).append(r)

        category_summary = {}
        for cat, items in categories.items():
            category_summary[cat] = {
                "count": len(items),
                "pass_rate_pct": round(100.0 * sum(1 for x in items if x["answer_metrics"]["passed"]) / len(items), 1),
                "avg_recall_at_k": _avg([x["retrieval_metrics"]["recall_at_k"] for x in items]),
                "avg_mrr": _avg([x["retrieval_metrics"]["mrr"] for x in items]),
                "avg_faithfulness": _avg([x["answer_metrics"]["faithfulness"] for x in items]),
                "avg_answer_relevancy": _avg([x["answer_metrics"]["answer_relevancy"] for x in items]),
                "avg_fact_correctness": _avg([x["answer_metrics"]["fact_correctness"] for x in items]),
            }

        summary = {
            "total_questions": len(per_question),
            "answerable_count": len(answerable),
            "abstention_count": len(abstentions),
            "overall_pass_rate_pct": round(100.0 * sum(1 for r in per_question if r["answer_metrics"]["passed"]) / n, 1),
            "answerable_accuracy_pct": round(
                100.0 * sum(1 for r in answerable if r["answer_metrics"]["passed"]) / max(len(answerable), 1), 1
            ),
            "abstention_accuracy_pct": round(
                100.0 * sum(1 for r in abstentions if r["answer_metrics"]["abstention_ok"]) / max(len(abstentions), 1), 1
            ),
            "avg_recall_at_k": _avg([r["retrieval_metrics"]["recall_at_k"] for r in per_question]),
            "avg_precision_at_k": _avg([r["retrieval_metrics"]["precision_at_k"] for r in per_question]),
            "avg_mrr": _avg([r["retrieval_metrics"]["mrr"] for r in per_question]),
            "avg_ndcg_at_k": _avg([r["retrieval_metrics"]["ndcg_at_k"] for r in per_question]),
            "avg_faithfulness": _avg([r["answer_metrics"]["faithfulness"] for r in per_question]),
            "avg_answer_relevancy": _avg([r["answer_metrics"]["answer_relevancy"] for r in per_question]),
            "avg_context_precision": _avg([r["answer_metrics"]["context_precision"] for r in per_question]),
            "avg_context_recall": _avg([r["answer_metrics"]["context_recall"] for r in per_question]),
            "avg_fact_correctness": _avg([r["answer_metrics"]["fact_correctness"] for r in per_question]),
            "ragas_samples_scored": {
                "faithfulness": len(ragas_f),
                "answer_relevancy": len(ragas_ar),
                "context_precision": len(ragas_cp),
                "context_recall": len(ragas_cr),
            },
            "avg_ragas_faithfulness": _avg(ragas_f) if ragas_f else None,
            "avg_ragas_answer_relevancy": _avg(ragas_ar) if ragas_ar else None,
            "avg_ragas_context_precision": _avg(ragas_cp) if ragas_cp else None,
            "avg_ragas_context_recall": _avg(ragas_cr) if ragas_cr else None,
            "avg_retrieval_ms": round(sum(r["latency_ms"]["retrieval_ms"] for r in per_question) / n, 2),
            "avg_rerank_ms": round(sum(r["latency_ms"]["rerank_ms"] for r in per_question) / n, 2),
            "avg_llm_ms": round(sum(r["latency_ms"]["llm_ms"] for r in per_question) / n, 2),
            "avg_total_ms": round(sum(r["latency_ms"]["total_ms"] for r in per_question) / n, 2),
        }

        return {
            "config": self.retrieval_config.to_dict(),
            "chunking_strategy": self.chunking_strategy,
            "summary": summary,
            "category_summary": category_summary,
            "per_question": per_question,
        }
