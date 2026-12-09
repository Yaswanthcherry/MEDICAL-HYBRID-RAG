"""
Day 4 Chunking Strategies Evaluation Suite
==========================================
Evaluates all 4 chunking strategies on `data/synthetic_medical_reports.md`:
  1. fixed        (DocumentProcessor, 768 chars / 128 overlap)
  2. parent_child (ParentChildChunker, 1600-char parents / 350-char children)
  3. contextual   (ContextualChunker, LLM context header for indexing, clean text for citations)
  4. semantic     (SemanticChunker, embedding shift + atomic table/lab preservation)

Metrics measured across 6 clinical questions:
  - Recall@5
  - MRR@5
  - Context Precision@5
  - Faithfulness / Numeric Accuracy
  - Citation Accuracy
  - Ingest, Retrieval, and LLM Response Latency (ms)
"""
from __future__ import annotations

import json
import os
import re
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

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
APP_DIR = os.path.join(ROOT_DIR, "app")
sys.path.insert(0, APP_DIR)

from dotenv import load_dotenv

load_dotenv(os.path.join(ROOT_DIR, ".env"))

from llm.groq_llm import GroqLLM
from rag.pipeline import RAGPipeline
from rag.prompt import build_prompt
from vectorstore.faiss_store import FAISSVectorStore


STRATEGIES = ["fixed", "parent_child", "contextual", "semantic"]

EVAL_QUESTIONS: List[Dict[str, Any]] = [
    {
        "id": "Q1",
        "target_record": "SYN-001",
        "question": "What is Patient SYN-001's HbA1c and its laboratory reference range?",
        "relevant_chunk_terms": ["6.0%", "4.0"],
        "answer_required_groups": [["6.0%"], ["4.0–5.6%", "4.0-5.6%", "4.0 to 5.6%"]],
    },
    {
        "id": "Q2",
        "target_record": "SYN-001",
        "question": "What are all the lipid profile values for Patient SYN-001?",
        "relevant_chunk_terms": ["218", "142", "42", "170"],
        "answer_required_groups": [["218"], ["142"], ["42"], ["170"]],
    },
    {
        "id": "Q3",
        "target_record": "SYN-002",
        "question": "What were Patient SYN-002's ECG and echocardiogram findings?",
        "relevant_chunk_terms": ["sinus rhythm", "58%"],
        "answer_required_groups": [
            ["sinus rhythm", "82", "t-wave"],
            ["58%", "lvef", "ejection fraction"],
            ["mitral regurgitation"],
        ],
    },
    {
        "id": "Q4",
        "target_record": "SYN-003",
        "question": "What organism was isolated from Patient SYN-003's sputum culture?",
        "relevant_chunk_terms": ["haemophilus influenzae"],
        "answer_required_groups": [["haemophilus influenzae"]],
    },
    {
        "id": "Q5",
        "target_record": "SYN-003",
        "question": "What treatment and follow-up were recorded for Patient SYN-003?",
        "relevant_chunk_terms": ["amoxicillin-clavulanate", "one week"],
        "answer_required_groups": [
            ["amoxicillin-clavulanate", "625"],
            ["paracetamol", "500"],
            ["one week", "1 week", "primary-care review"],
            ["six weeks", "6 weeks", "chest x-ray"],
        ],
    },
    {
        "id": "Q6",
        "target_record": "SYN-002",
        "question": "What was Patient SYN-002's troponin level after three hours?",
        "relevant_chunk_terms": ["4 ng/l", "3 hours"],
        "answer_required_groups": [["4 ng/l", "4ng/l"]],
    },
]


def _chunk_text_for_eval(doc: Dict[str, Any]) -> str:
    return (doc.get("original_text") or doc.get("text", "")).lower()


def compute_recall_at_k(docs: List[Dict[str, Any]], terms: List[str]) -> float:
    if not terms:
        return 1.0
    combined = " ".join(_chunk_text_for_eval(d) for d in docs)
    hits = sum(1 for t in terms if t.lower() in combined)
    return hits / len(terms)


def compute_mrr_at_k(docs: List[Dict[str, Any]], terms: List[str]) -> float:
    """Reciprocal rank of the first retrieved chunk containing all primary terms
    (or majority when multi-part)."""
    for rank, doc in enumerate(docs, 1):
        txt = _chunk_text_for_eval(doc)
        if all(t.lower() in txt for t in terms):
            return 1.0 / rank
    # Fallback: first chunk containing at least one key term
    for rank, doc in enumerate(docs, 1):
        txt = _chunk_text_for_eval(doc)
        if any(t.lower() in txt for t in terms):
            return 0.5 / rank
    return 0.0


def compute_context_precision(
    docs: List[Dict[str, Any]], target_record: str, terms: List[str]
) -> float:
    if not docs:
        return 0.0
    relevant = 0
    for doc in docs:
        txt = _chunk_text_for_eval(doc)
        doc_id = (doc.get("document_id") or "").upper()
        if any(t.lower() in txt for t in terms) or (doc_id == target_record.upper()):
            relevant += 1
    return relevant / len(docs)


def check_numeric_faithfulness(answer: str, required_groups: List[List[str]]) -> float:
    ans = (answer or "").lower()
    if not required_groups:
        return 1.0
    matched = sum(1 for grp in required_groups if any(alt.lower() in ans for alt in grp))
    return matched / len(required_groups)


def check_citation_accuracy(
    answer: str, docs: List[Dict[str, Any]], target_record: str
) -> bool:
    ans = (answer or "").lower()
    has_citation = bool(
        re.search(r"\[\d+\]|source:|synthetic_medical_reports|syn-00\d|record", ans)
    )
    target_in_docs = any(
        (d.get("document_id") or "").upper() == target_record.upper()
        or target_record.lower() in _chunk_text_for_eval(d)
        for d in docs
    )
    return has_citation and target_in_docs


def main():
    corpus_path = os.path.join(ROOT_DIR, "data", "synthetic_medical_reports.md")
    if not os.path.exists(corpus_path):
        raise FileNotFoundError(f"Corpus not found: {corpus_path}")

    api_key = os.getenv("GROQ_API_KEY", "")
    if not api_key:
        raise RuntimeError("GROQ_API_KEY is required in .env to run chunking_evaluation.py")

    print("=" * 92)
    print("DAY 4 CHUNKING STRATEGIES EVALUATION — MEDICAL HYBRID RAG")
    print("=" * 92)
    print(f"Corpus: {corpus_path}\n", flush=True)

    llm = GroqLLM(api_key=api_key, model="qwen/qwen3.8-27b", temperature=0.1, max_tokens=512)
    summary_rows: List[Dict[str, Any]] = []
    full_report: Dict[str, Any] = {"corpus": os.path.basename(corpus_path), "strategies": {}}

    for strategy in STRATEGIES:
        print("-" * 92)
        print(f"Evaluating Chunking Strategy: '{strategy}'", flush=True)

        with tempfile.TemporaryDirectory() as tmpdir:
            store = FAISSVectorStore(persist_directory=tmpdir)
            pipeline = RAGPipeline(
                vector_store=store,
                llm=llm,
                chunk_size=768,
                chunk_overlap=128,
                top_k=5,
                rrf_k=60,
                chunking_strategy=strategy,
            )

            t_ing0 = time.perf_counter()
            indexed_chunks = pipeline.ingest(corpus_path, chunking_strategy=strategy, reset_index=True)
            ingest_ms = round((time.perf_counter() - t_ing0) * 1000.0, 2)

            # Verify parent_store persistence round-trip for parent_child
            parent_count = len(pipeline.parent_store)
            if strategy == "parent_child":
                reloaded = FAISSVectorStore(persist_directory=tmpdir)
                assert reloaded.load(), "Failed to reload persisted parent_child store"
                assert len(reloaded.parent_store) == parent_count, "parent_store.json mismatch on reload"

            records = []
            for q_item in EVAL_QUESTIONS:
                q_text = q_item["question"]
                docs, trace = pipeline.retrieve_with_trace(
                    query=q_text,
                    top_k=5,
                    mode="hybrid",
                    chunking_strategy=strategy,
                )

                # Verify contextual chunks keep clean original text in build_prompt
                prompt = build_prompt(q_text, docs)
                if strategy == "contextual":
                    assert "[Context:" not in prompt, "Context header leaked into build_prompt!"

                t_llm0 = time.perf_counter()
                answer = pipeline.generate(prompt)
                llm_ms = round((time.perf_counter() - t_llm0) * 1000.0, 2)

                recall_5 = compute_recall_at_k(docs, q_item["relevant_chunk_terms"])
                mrr_5 = compute_mrr_at_k(docs, q_item["relevant_chunk_terms"])
                ctx_prec = compute_context_precision(
                    docs, q_item["target_record"], q_item["relevant_chunk_terms"]
                )
                faith_acc = check_numeric_faithfulness(answer, q_item["answer_required_groups"])
                cite_ok = check_citation_accuracy(answer, docs, q_item["target_record"])

                rec = {
                    "id": q_item["id"],
                    "question": q_text,
                    "recall_at_5": round(recall_5, 3),
                    "mrr_at_5": round(mrr_5, 3),
                    "context_precision": round(ctx_prec, 3),
                    "faithfulness_numeric_acc": round(faith_acc, 3),
                    "citation_accurate": cite_ok,
                    "retrieval_ms": trace["retrieval_ms"],
                    "llm_ms": llm_ms,
                    "total_ms": round(trace["retrieval_ms"] + llm_ms, 2),
                    "parent_mapped": trace.get("parent_mapped", False),
                    "answer_preview": answer.replace("\n", " ")[:180],
                }
                records.append(rec)
                print(
                    f"  {q_item['id']} | R@5={recall_5:.2f} MRR@5={mrr_5:.2f} "
                    f"Prec={ctx_prec:.2f} NumAcc={faith_acc:.2f} Cite={'OK' if cite_ok else 'NO'} "
                    f"| ret={trace['retrieval_ms']:.1f}ms llm={llm_ms:.0f}ms",
                    flush=True,
                )
                time.sleep(0.5)

            n_q = len(records)
            row = {
                "strategy": strategy,
                "indexed_chunks": len(indexed_chunks),
                "parent_chunks": parent_count,
                "ingest_ms": ingest_ms,
                "recall_at_5_pct": round(100 * sum(r["recall_at_5"] for r in records) / n_q, 1),
                "mrr_at_5": round(sum(r["mrr_at_5"] for r in records) / n_q, 3),
                "context_precision_pct": round(100 * sum(r["context_precision"] for r in records) / n_q, 1),
                "faithfulness_numeric_pct": round(100 * sum(r["faithfulness_numeric_acc"] for r in records) / n_q, 1),
                "citation_accuracy_pct": round(100 * sum(1 for r in records if r["citation_accurate"]) / n_q, 1),
                "avg_retrieval_ms": round(sum(r["retrieval_ms"] for r in records) / n_q, 1),
                "avg_llm_ms": round(sum(r["llm_ms"] for r in records) / n_q, 1),
                "avg_total_ms": round(sum(r["total_ms"] for r in records) / n_q, 1),
            }
            summary_rows.append(row)
            full_report["strategies"][strategy] = {"summary": row, "records": records}

    os.makedirs(os.path.join(ROOT_DIR, "scratch"), exist_ok=True)
    out_path = os.path.join(ROOT_DIR, "scratch", "chunking_evaluation_results.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(full_report, f, indent=2)

    print("\n" + "=" * 92)
    print("DAY 4 CHUNKING COMPARISON TABLE")
    print("=" * 92)
    print(
        "| Strategy | Chunks (Parents) | Recall@5 | MRR@5 | Ctx Prec@5 | Numeric Acc | Citation Acc | Ret (ms) | LLM (ms) |"
    )
    print("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
    for r in summary_rows:
        chunk_col = f"{r['indexed_chunks']} ({r['parent_chunks']})" if r["parent_chunks"] else f"{r['indexed_chunks']}"
        print(
            f"| {r['strategy']} | {chunk_col} | {r['recall_at_5_pct']:.1f}% | {r['mrr_at_5']:.3f} | "
            f"{r['context_precision_pct']:.1f}% | {r['faithfulness_numeric_pct']:.1f}% | "
            f"{r['citation_accuracy_pct']:.1f}% | {r['avg_retrieval_ms']:.1f} | {r['avg_llm_ms']:.1f} |"
        )
    print(f"\n[OK] Evaluation results saved to: {out_path}", flush=True)


if __name__ == "__main__":
    main()
