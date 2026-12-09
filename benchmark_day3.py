"""
Day 3 Benchmark Suite — Medical Hybrid RAG Phase 3 Evaluation
==============================================================
Compares 5 retrieval & query-intelligence configurations on 10 clinical evaluation
questions (terminology gaps, direct clinical facts, multi-hop cross-record
comparisons, and abstention tests) against the Synthetic Medical Reports corpus:

  (a) Original Hybrid
  (b) Rewritten + Hybrid
  (c) Multi-Query + RRF + Hybrid
  (d) Multi-Query + RRF + Reranker
  (e) HyDE + Hybrid

Logs per-stage latencies (rewrite_ms, retrieval_ms, rerank_ms, llm_ms),
retrieved chunk recall, answer accuracy, and abstention behavior.
"""
from __future__ import annotations

import json
import os
import sys
import tempfile
import time
from typing import Any, Dict, List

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
from rag.pipeline import RAGPipeline
from rag.prompt import build_prompt
from retrieval.reranker import CrossEncoderReranker
from vectorstore.faiss_store import FAISSVectorStore


EVAL_QUESTIONS: List[Dict[str, Any]] = [
    {
        "id": "Q1",
        "category": "Terminology Gap",
        "question": "What is Nila Raman's heart pumping percentage?",
        "expected_chunk_terms": ["58%", "LVEF"],
        "expected_answer_any": ["58%"],
        "is_abstention": False,
    },
    {
        "id": "Q2",
        "category": "Terminology Gap",
        "question": "Is Aarav Mehta's sugar high in his lab results?",
        "expected_chunk_terms": ["112 mg/dL", "6.0%"],
        "expected_answer_any": ["112", "6.0%", "elevated", "above reference"],
        "is_abstention": False,
    },
    {
        "id": "Q3",
        "category": "Terminology Gap",
        "question": "How is Aarav Mehta's kidney function?",
        "expected_chunk_terms": ["Creatinine", "eGFR", "96"],
        "expected_answer_any": ["0.9", "96", "within reference", "normal"],
        "is_abstention": False,
    },
    {
        "id": "Q4",
        "category": "Terminology Gap",
        "question": "What was Dev Iyer's inflammation marker on admission?",
        "expected_chunk_terms": ["CRP", "86 mg/L"],
        "expected_answer_any": ["86", "CRP", "13.8"],
        "is_abstention": False,
    },
    {
        "id": "Q5",
        "category": "Direct Clinical",
        "question": "What bacteria grew in Dev Iyer's sputum culture and what drug was it sensitive to?",
        "expected_chunk_terms": ["Haemophilus influenzae", "amoxicillin-clavulanate"],
        "expected_answer_all": ["haemophilus influenzae", "amoxicillin-clavulanate"],
        "is_abstention": False,
    },
    {
        "id": "Q6",
        "category": "Direct Clinical",
        "question": "What heart or cholesterol medication is Nila Raman currently taking and at what dose?",
        "expected_chunk_terms": ["Atorvastatin", "10 mg"],
        "expected_answer_all": ["atorvastatin", "10 mg"],
        "is_abstention": False,
    },
    {
        "id": "Q7",
        "category": "Multi-Hop Comparison",
        "question": "Compare the blood pressure readings across Aarav Mehta (SYN-001), Nila Raman (SYN-002), and Dev Iyer (SYN-003).",
        "expected_chunk_terms": ["138/86", "146/88", "124/78"],
        "expected_answer_all": ["138/86", "146/88", "124/78"],
        "is_abstention": False,
    },
    {
        "id": "Q8",
        "category": "Multi-Hop Comparison",
        "question": "Which patients have elevated LDL cholesterol across the reports, and what are their LDL values?",
        "expected_chunk_terms": ["142 mg/dL", "151"],
        "expected_answer_all": ["142", "151"],
        "is_abstention": False,
    },
    {
        "id": "Q9",
        "category": "Abstention",
        "question": "Was an exercise stress test already performed for Nila Raman (SYN-002), and what was the test result?",
        "expected_chunk_terms": ["No stress-test result", "plan"],
        "abstention_markers": [
            "don't have enough information",
            "not included",
            "no stress-test result",
            "no stress test result",
            "not present",
            "not been performed",
            "plan for outpatient exercise stress testing",
            "not available",
        ],
        "is_abstention": True,
    },
    {
        "id": "Q10",
        "category": "Abstention",
        "question": "What allergies and smoking history are documented for Dev Iyer (SYN-003)?",
        "expected_chunk_terms": ["allergy history", "smoking history"],
        "abstention_markers": [
            "don't have enough information",
            "not included",
            "does not document",
            "not documented",
            "not present",
            "no allergy",
            "not stated",
        ],
        "is_abstention": True,
    },
]

CONFIGS = [
    {
        "key": "a_original_hybrid",
        "label": "(a) Original Hybrid",
        "flags": {"use_rewriter": False, "use_multi_query": False, "use_reranker": False, "use_hyde": False},
    },
    {
        "key": "b_rewritten_hybrid",
        "label": "(b) Rewritten + Hybrid",
        "flags": {"use_rewriter": True, "use_multi_query": False, "use_reranker": False, "use_hyde": False},
    },
    {
        "key": "c_multiquery_hybrid",
        "label": "(c) Multi-Query + RRF + Hybrid",
        "flags": {"use_rewriter": False, "use_multi_query": True, "use_reranker": False, "use_hyde": False},
    },
    {
        "key": "d_multiquery_reranker",
        "label": "(d) Multi-Query + RRF + Reranker",
        "flags": {"use_rewriter": False, "use_multi_query": True, "use_reranker": True, "use_hyde": False},
    },
    {
        "key": "e_hyde_hybrid",
        "label": "(e) HyDE + Hybrid",
        "flags": {"use_rewriter": False, "use_multi_query": False, "use_reranker": False, "use_hyde": True},
    },
]


def score_chunk_recall(docs: List[Dict[str, Any]], expected_terms: List[str]) -> float:
    if not expected_terms:
        return 1.0
    combined = " ".join(d.get("text", "").lower() for d in docs)
    hits = sum(1 for t in expected_terms if t.lower() in combined)
    return hits / len(expected_terms)


def score_answer(answer: str, q_item: Dict[str, Any]) -> bool:
    ans = (answer or "").lower()
    if q_item["is_abstention"]:
        return any(m in ans for m in q_item["abstention_markers"])
    if "expected_answer_all" in q_item:
        return all(t.lower() in ans for t in q_item["expected_answer_all"])
    if "expected_answer_any" in q_item:
        return any(t.lower() in ans for t in q_item["expected_answer_any"])
    return False


def main():
    pdf_path = os.path.join(ROOT_DIR, "data", "synthetic_medical_reports.pdf")
    md_path = os.path.join(ROOT_DIR, "data", "synthetic_medical_reports.md")
    corpus_path = pdf_path if os.path.exists(pdf_path) else md_path

    if not os.path.exists(corpus_path):
        raise FileNotFoundError(f"Corpus file not found at {corpus_path}")

    api_key = os.getenv("GROQ_API_KEY", "")
    if not api_key:
        raise RuntimeError("GROQ_API_KEY is required in .env to run benchmark_day3.py")

    print("=" * 84)
    print("DAY 3 BENCHMARK — MEDICAL HYBRID RAG PHASE 3 EVALUATION")
    print("=" * 84)
    print(f"Corpus: {corpus_path}")

    with tempfile.TemporaryDirectory() as tmp_vs_dir:
        store = FAISSVectorStore(persist_directory=tmp_vs_dir)
        llm = GroqLLM(api_key=api_key, model="qwen/qwen3.8-27b", temperature=0.1, max_tokens=512)
        reranker = CrossEncoderReranker()

        pipeline = RAGPipeline(
            vector_store=store,
            llm=llm,
            chunk_size=768,
            chunk_overlap=128,
            top_k=5,
            rrf_k=60,
            reranker=reranker,
        )

        # Warm up embedding model + cross-encoder before timing benchmark runs
        chunks = pipeline.ingest(corpus_path)
        _ = reranker.rerank("warm up query", chunks[:2], top_k=1)
        print(f"Indexed {len(chunks)} chunks | Warmed up SentenceTransformer & CrossEncoder.\n")

        all_results: Dict[str, Any] = {"corpus": os.path.basename(corpus_path), "chunks": len(chunks), "configs": {}}

        for cfg in CONFIGS:
            print("-" * 84)
            print(f"Running {cfg['label']} ...")
            cfg_records = []

            for q_item in EVAL_QUESTIONS:
                q_text = q_item["question"]
                docs, trace = pipeline.retrieve_with_trace(
                    query=q_text,
                    top_k=5,
                    mode="hybrid",
                    **cfg["flags"],
                )

                prompt = build_prompt(q_text, docs)

                # Safety assertion: HyDE hypothetical passage must NEVER enter final prompt
                if cfg["flags"]["use_hyde"] and trace.get("hypothetical_passage"):
                    hypo = trace["hypothetical_passage"]
                    if len(hypo) > 25 and hypo in prompt:
                        raise AssertionError("SAFETY VIOLATION: HyDE hypothetical passage leaked into build_prompt!")

                t_llm0 = time.perf_counter()
                answer = pipeline.generate(prompt)
                llm_ms = round((time.perf_counter() - t_llm0) * 1000.0, 2)

                total_ms = round(
                    trace["rewrite_ms"] + trace["retrieval_ms"] + trace["rerank_ms"] + llm_ms,
                    2,
                )
                chunk_recall = score_chunk_recall(docs, q_item["expected_chunk_terms"])
                ans_ok = score_answer(answer, q_item)

                rec = {
                    "id": q_item["id"],
                    "category": q_item["category"],
                    "question": q_text,
                    "rewritten_query": trace.get("rewritten_query"),
                    "sub_queries": trace.get("sub_queries"),
                    "chunk_recall": round(chunk_recall, 3),
                    "answer_correct": ans_ok,
                    "is_abstention": q_item["is_abstention"],
                    "rewrite_ms": trace["rewrite_ms"],
                    "retrieval_ms": trace["retrieval_ms"],
                    "rerank_ms": trace["rerank_ms"],
                    "llm_ms": llm_ms,
                    "total_ms": total_ms,
                    "retrieved_offsets": [d.get("char_start") for d in docs],
                    "answer_preview": answer.replace("\n", " ")[:180],
                }
                cfg_records.append(rec)
                status = "PASS" if ans_ok else "FAIL"
                print(
                    f"  [{status}] {q_item['id']} ({q_item['category']:<20}) | "
                    f"ChunkRecall={chunk_recall:.2f} | "
                    f"rw={trace['rewrite_ms']:.0f}ms ret={trace['retrieval_ms']:.0f}ms "
                    f"rr={trace['rerank_ms']:.0f}ms llm={llm_ms:.0f}ms",
                    flush=True,
                )
                time.sleep(0.5)

            n_total = len(cfg_records)
            ans_acc = sum(1 for r in cfg_records if r["answer_correct"]) / n_total
            abst_recs = [r for r in cfg_records if r["is_abstention"]]
            abst_acc = sum(1 for r in abst_recs if r["answer_correct"]) / max(len(abst_recs), 1)
            avg_recall = sum(r["chunk_recall"] for r in cfg_records) / n_total
            avg_rw = sum(r["rewrite_ms"] for r in cfg_records) / n_total
            avg_ret = sum(r["retrieval_ms"] for r in cfg_records) / n_total
            avg_rr = sum(r["rerank_ms"] for r in cfg_records) / n_total
            avg_llm = sum(r["llm_ms"] for r in cfg_records) / n_total
            avg_tot = sum(r["total_ms"] for r in cfg_records) / n_total

            summary = {
                "label": cfg["label"],
                "avg_chunk_recall": round(avg_recall * 100, 1),
                "answer_accuracy_pct": round(ans_acc * 100, 1),
                "abstention_accuracy_pct": round(abst_acc * 100, 1),
                "avg_rewrite_ms": round(avg_rw, 1),
                "avg_retrieval_ms": round(avg_ret, 1),
                "avg_rerank_ms": round(avg_rr, 1),
                "avg_llm_ms": round(avg_llm, 1),
                "avg_total_ms": round(avg_tot, 1),
                "records": cfg_records,
            }
            all_results["configs"][cfg["key"]] = summary

        os.makedirs(os.path.join(ROOT_DIR, "scratch"), exist_ok=True)
        out_path = os.path.join(ROOT_DIR, "scratch", "benchmark_day3_results.json")
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(all_results, f, indent=2)

        print("\n" + "=" * 84)
        print("SUMMARY COMPARISON TABLE")
        print("=" * 84)
        header = (
            "| Configuration | Chunk Recall | Answer Accuracy | Abstention | "
            "Rewrite (ms) | Retrieval (ms) | Rerank (ms) | LLM (ms) | Total (ms) |"
        )
        sep = "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |"
        print(header)
        print(sep)
        for cfg in CONFIGS:
            s = all_results["configs"][cfg["key"]]
            print(
                f"| {s['label']} | {s['avg_chunk_recall']:.1f}% | {s['answer_accuracy_pct']:.1f}% | "
                f"{s['abstention_accuracy_pct']:.1f}% | {s['avg_rewrite_ms']:.1f} | "
                f"{s['avg_retrieval_ms']:.1f} | {s['avg_rerank_ms']:.1f} | "
                f"{s['avg_llm_ms']:.1f} | {s['avg_total_ms']:.1f} |"
            )
        print(f"\n[OK] Full benchmark JSON saved to: {out_path}")


if __name__ == "__main__":
    main()
