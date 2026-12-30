"""
Offline Day 26 Advanced RAG Optimization Tests:
1. Enriched clinical metadata extraction (report_id, document_type, report_date, patient_name)
2. Pre-fusion metadata filtering across FAISS, BM25, HybridRetriever, tools, and pipeline
3. Deterministic clinical abbreviation expansion & SYN-XXX drift guard in QueryRewriter
4. Batched CrossEncoderReranker, MetadataAwareReranker, & bounded select_context_chunks
"""
from __future__ import annotations

import os
import sys

_TESTS_DIR = os.path.dirname(os.path.abspath(__file__))
_ROOT_DIR = os.path.abspath(os.path.join(_TESTS_DIR, ".."))
_APP_DIR = os.path.join(_ROOT_DIR, "app")
if _APP_DIR not in sys.path:
    sys.path.insert(0, _APP_DIR)
if _ROOT_DIR not in sys.path:
    sys.path.insert(0, _ROOT_DIR)

from ingestion.document_processor import (  # noqa: E402
    DocumentProcessor,
    extract_clinical_metadata,
    matches_metadata_filter,
)
from rag.prompt import build_context_block, select_context_chunks  # noqa: E402
from retrieval.query_rewriter import (  # noqa: E402
    QueryRewriter,
    enforce_patient_id_guard,
    expand_medical_terms,
)
from retrieval.reranker import CrossEncoderReranker, MetadataAwareReranker  # noqa: E402
from retrieval.retrieval_config import RetrievalConfig  # noqa: E402
from tests.conftest import StubCrossEncoderModel, StubGroqLLM  # noqa: E402


def test_enriched_clinical_metadata_fields(synthetic_corpus_path: str) -> None:
    proc = DocumentProcessor(chunk_size=768, chunk_overlap=128)
    chunks = proc.process_file(synthetic_corpus_path)
    assert len(chunks) >= 10

    by_rep = {}
    for c in chunks:
        rid = c.get("report_id")
        if rid:
            by_rep.setdefault(rid, []).append(c)

    assert {"SYN-001", "SYN-002", "SYN-003"}.issubset(by_rep.keys())

    syn1 = by_rep["SYN-001"][0]
    assert syn1["document_type"] == "preventive_assessment"
    assert syn1["report_date"] == "2026-02-12"
    assert syn1["patient_name"] == "Aarav Mehta"

    syn2 = by_rep["SYN-002"][0]
    assert syn2["document_type"] == "cardiology_outpatient"
    assert syn2["report_date"] == "2026-03-04"
    assert syn2["patient_name"] == "Nila Raman"

    syn3_chunks = by_rep["SYN-003"]
    syn3 = next(c for c in syn3_chunks if c.get("report_date"))
    assert syn3["document_type"] == "respiratory_admission"
    assert syn3["report_date"] == "2026-04-18"
    assert syn3["patient_name"] == "Dev Iyer"

    # Non-SYN synthetic inline check preserves backward compatibility
    ad_hoc = extract_clinical_metadata("Hemoglobin 14.6 g/dL", source="lab.md")
    assert "document_id" in ad_hoc and "report_id" in ad_hoc and "document_type" in ad_hoc


def test_prefusion_metadata_filtering_zero_cross_patient_leak(offline_pipeline) -> None:
    # 1. document_type pre-filter isolates cardiology SYN-002 chunks cleanly
    docs_card, trace_card = offline_pipeline.retrieve_with_trace(
        "What are the cholesterol and oxygen measurements?",
        top_k=5,
        mode="hybrid_rrf",
        use_reranker=False,
        metadata_filter={"document_type": "cardiology_outpatient"},
    )
    assert len(docs_card) >= 1
    assert all(d.get("report_id") == "SYN-002" for d in docs_card)
    assert trace_card["metadata_filter"] == {"document_type": "cardiology_outpatient"}

    # 2. Date range pre-filter isolates SYN-003 (April 2026) cleanly
    docs_apr = offline_pipeline.retrieve(
        "creatinine and oxygen saturation",
        top_k=5,
        mode="dense",
        metadata_filter={"date_from": "2026-04-01", "date_to": "2026-04-30"},
    )
    assert len(docs_apr) >= 1
    assert all(d.get("report_id") == "SYN-003" for d in docs_apr)

    # 3. Direct dense & BM25 pre-scoring ACL isolation + fail-closed empty filter
    bm25_syn1 = offline_pipeline.bm25_retriever.retrieve_with_scores(
        "cholesterol",
        top_k=5,
        metadata_filter={"patient_id": "SYN-001", "authorized_patient_ids": ["SYN-001"]},
    )
    assert len(bm25_syn1) >= 1
    assert all(d.get("report_id") == "SYN-001" for d in bm25_syn1)

    empty_acl = offline_pipeline.vector_store.similarity_search_with_scores(
        "HbA1c",
        top_k=5,
        metadata_filter={"authorized_patient_ids": []},
    )
    assert empty_acl == []
    assert matches_metadata_filter({"report_id": "SYN-002"}, {"authorized_patient_ids": ["SYN-001"]}) is False


def test_query_rewriter_medical_expansion_and_patient_id_guard() -> None:
    rewriter_offline = QueryRewriter(llm=None)
    res_lft = rewriter_offline.rewrite("What is SYN-001's LFT?")
    assert "SYN-001" in res_lft["rewritten_query"]
    assert "ALT" in res_lft["rewritten_query"]
    assert "SYN-001" in res_lft["patient_ids_preserved"]

    exp_cbc, labels = expand_medical_terms("Check SYN-003 CBC and CRP and eGFR")
    assert "hemoglobin" in exp_cbc.lower()
    assert "c-reactive protein" in exp_cbc.lower() or "c-reactive" in exp_cbc.lower()
    assert "creatinine" in exp_cbc.lower()
    assert len(labels) >= 3

    # Post-LLM SYN-XXX guard strips drifted foreign ID and restores original ID
    guarded, kept = enforce_patient_id_guard(
        "What is SYN-001's HbA1c?",
        "Check SYN-002 glycated hemoglobin HbA1c",
    )
    assert "SYN-001" in guarded
    assert "SYN-002" not in guarded
    assert kept == ["SYN-001"]

    # LLM rewriter mock attempting patient drift is corrected automatically
    drifting_llm = StubGroqLLM(custom_fn=lambda _p: "What is SYN-003 left ventricular ejection fraction")
    rw_llm = QueryRewriter(llm=drifting_llm)
    res_guard = rw_llm.rewrite("What is SYN-002's LVEF?")
    assert "SYN-002" in res_guard["rewritten_query"]
    assert "SYN-003" not in res_guard["rewritten_query"]


def test_batched_rerankers_and_bounded_context_selection(offline_pipeline) -> None:
    docs = [
        {
            "chunk_id": "c1",
            "report_id": "SYN-001",
            "document_id": "SYN-001",
            "document_type": "preventive_assessment",
            "report_date": "2026-02-12",
            "section": "Laboratory results",
            "text": "Patient SYN-001 HbA1c: 6.0% ALT: 31 U/L eGFR: 96 mL/min/1.73m2. " * 3,
            "rrf_norm_score": 0.95,
            "relevance_score": 0.92,
        },
        {
            "chunk_id": "c2",
            "report_id": "SYN-001",
            "document_id": "SYN-001",
            "document_type": "preventive_assessment",
            "report_date": "2026-02-12",
            "section": "Vitals",
            "text": "Patient SYN-001 blood pressure 138/86 mmHg. " * 5,
            "rrf_norm_score": 0.65,
            "relevance_score": 0.62,
        },
        {
            "chunk_id": "c3",
            "report_id": "SYN-002",
            "document_id": "SYN-002",
            "document_type": "cardiology_outpatient",
            "report_date": "2026-03-04",
            "section": "Investigations",
            "text": "Patient SYN-002 LVEF 58% troponin 4 ng/L. " * 8,
            "rrf_norm_score": 0.25,
            "relevance_score": 0.22,
        },
    ]

    ce = CrossEncoderReranker(model=StubCrossEncoderModel(), batch_size=2)
    ce_out = ce.rerank("SYN-001 HbA1c", docs, top_k=3, batch_size=2)
    assert len(ce_out) == 3
    assert ce_out[0]["report_id"] == "SYN-001"
    assert ce_out[0]["rerank_strategy"] == "cross_encoder"

    ma = MetadataAwareReranker()
    ma_out = ma.rerank("SYN-001 HbA1c", docs, top_k=3)
    assert ma_out[0]["report_id"] == "SYN-001"
    assert ma_out[0]["rerank_strategy"] == "metadata_aware"

    selected, meta = select_context_chunks(docs, max_context_chars=300, min_score=0.35, score_dropoff=0.4)
    assert meta["dropped_low_score"] >= 1
    assert meta["context_chars"] <= 300
    assert all(d["chunk_id"] != "c3" for d in selected)

    ctx_block = build_context_block(docs, max_context_chars=300, min_score=0.35)
    assert "SYN-001" in ctx_block
    assert "SYN-002" not in ctx_block
    assert "Type: preventive_assessment" in ctx_block

    # End-to-end bounded pipeline query with metadata_filter & context budget
    cfg = RetrievalConfig(
        mode="hybrid_rrf_rerank",
        rerank_strategy="metadata_aware",
        max_context_chars=900,
        context_score_dropoff=0.45,
        final_top_k=5,
        rerank_top_k=5,
    )
    res = offline_pipeline.run_with_details(
        "What is SYN-001's HbA1c?",
        config=cfg,
        use_rewriter=True,
        use_cache=False,
        metadata_filter={"document_type": "preventive_assessment"},
    )
    assert "6.0%" in res["answer"]
    assert res["trace"]["rerank_strategy"] == "metadata_aware"
    assert res["trace"]["context_selection"]["context_chars"] <= 900
