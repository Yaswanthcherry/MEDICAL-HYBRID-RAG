"""
Read-Only Scoped Medical Hybrid RAG MCP Server (Day 15).

Exposes authorized, schema-validated read-only tools over Model Context Protocol
(`stdio` transport via `FastMCP` / `MCPServer`):
  1. `search_medical_reports(query, patient_id=None, authorized_patient_ids=None, top_k=5)`
  2. `get_report_details(report_id, authorized_patient_ids=None)`
  3. `get_report_test_results(report_id, authorized_patient_ids=None)`

Security & Safety Boundaries:
  - Strictly read-only (`ToolAnnotations(readOnlyHint=True)`).
  - Never exposes DB credentials, Neo4j/Groq URIs, keys, or raw Cypher/SQL execution.
  - Enforces strict `^SYN-\\d{3}$` ID validation, query length bounds, top_k caps,
    and `authorized_patient_ids` ACL checks before touching retrieval or graph stores.
  - Validates retrieved evidence via `EvidenceValidationSubgraph` so undocumented clinical
    topics (e.g., `SYN-002` angiography, `SYN-003` smoking history) abstain cleanly.
"""
from __future__ import annotations

import contextlib
import io
import os
import re
import sys
import time
from typing import Any, Dict, List, Optional

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("TQDM_DISABLE", "1")

_APP_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
_ROOT_DIR = os.path.abspath(os.path.join(_APP_DIR, ".."))
_SELF_MCP_DIR = os.path.dirname(os.path.abspath(__file__))

# Ensure PyPI `mcp` SDK loads cleanly even when `app/` is ahead of site-packages
_norm_app = os.path.normcase(os.path.abspath(_APP_DIR))
_existing_mcp = sys.modules.get("mcp")
if _existing_mcp is not None and os.path.abspath(getattr(_existing_mcp, "__file__", "") or "").startswith(_SELF_MCP_DIR):
    for _k in [n for n in list(sys.modules) if n == "mcp" or n.startswith("mcp.")]:
        sys.modules.pop(_k, None)
sys.path[:] = [e for e in sys.path if not (e and os.path.normcase(os.path.abspath(e)) == _norm_app)]

try:
    from mcp.server.fastmcp import FastMCP  # mcp 1.x
except ImportError:  # pragma: no cover - mcp 2.x
    from mcp.server import MCPServer as FastMCP

from mcp.types import ToolAnnotations

if _ROOT_DIR not in sys.path:
    sys.path.insert(0, _ROOT_DIR)
if _APP_DIR not in sys.path:
    sys.path.append(_APP_DIR)

from graph.graph_retriever import GraphRetriever
from orchestration.subgraphs.evidence_subgraph import EvidenceValidationSubgraph
from rag.pipeline import RAGPipeline
from retrieval.reranker import CrossEncoderReranker
from retrieval.retrieval_config import RetrievalConfig
from services.reliability import RAGValidationError, validate_query
from security.adversarial_guard import (
    inspect_query as guard_inspect_query,
    sanitize_retrieved_documents,
)
from tools.retrieval_tools import _filter_by_patient_id, hybrid_search_tool
from vectorstore.faiss_store import FAISSVectorStore

SERVER_NAME = "Medical-RAG-Tools"
_VALID_ID_RE = re.compile(r"^SYN-\d{3}$", re.IGNORECASE)
_IN_TEXT_ID_RE = re.compile(r"\bSYN-\d{3}\b", re.IGNORECASE)
_MAX_MCP_QUERY_LEN = 1000
_MIN_TOP_K = 1
_MAX_TOP_K = 20

_RUNTIME_CACHE: Dict[str, Any] = {
    "pipeline": None,
    "graph_retriever": None,
    "evidence_subgraph": None,
}


def _get_graph_retriever() -> GraphRetriever:
    if _RUNTIME_CACHE["graph_retriever"] is None:
        with contextlib.redirect_stdout(sys.stderr):
            _RUNTIME_CACHE["graph_retriever"] = GraphRetriever()
    return _RUNTIME_CACHE["graph_retriever"]


def _get_evidence_subgraph() -> EvidenceValidationSubgraph:
    if _RUNTIME_CACHE["evidence_subgraph"] is None:
        _RUNTIME_CACHE["evidence_subgraph"] = EvidenceValidationSubgraph()
    return _RUNTIME_CACHE["evidence_subgraph"]


def _get_pipeline() -> RAGPipeline:
    """Lazily load FAISS/BM25/CrossEncoder retrieval stack without touching stdout."""
    if _RUNTIME_CACHE["pipeline"] is not None:
        return _RUNTIME_CACHE["pipeline"]

    with contextlib.redirect_stdout(io.StringIO()):
        store = FAISSVectorStore()
        store.load()
        cfg = RetrievalConfig(
            mode="hybrid_rrf_rerank",
            dense_top_k=15,
            bm25_top_k=15,
            final_top_k=5,
            rerank_top_k=5,
            rrf_k=60,
            rerank_enabled=True,
        )
        reranker = CrossEncoderReranker()
        pipeline = RAGPipeline(
            vector_store=store,
            llm=None,
            reranker=reranker,
            chunking_strategy="contextual",
            retrieval_config=cfg,
            graph_retriever=_get_graph_retriever(),
        )
        if store.document_count == 0:
            default_corpus = os.path.join(_ROOT_DIR, "data", "synthetic_medical_reports.md")
            if os.path.exists(default_corpus):
                pipeline.ingest(default_corpus, chunking_strategy="contextual", reset_index=True)
        elif not pipeline.bm25_retriever.documents:
            pipeline.bm25_retriever.index_documents(store._documents)

        _RUNTIME_CACHE["pipeline"] = pipeline
    return _RUNTIME_CACHE["pipeline"]


def configure_runtime(
    pipeline: Optional[RAGPipeline] = None,
    graph_retriever: Optional[GraphRetriever] = None,
) -> None:
    """Allow dependency injection for tests without altering production defaults."""
    if pipeline is not None:
        _RUNTIME_CACHE["pipeline"] = pipeline
        if getattr(pipeline, "graph_retriever", None) is not None and graph_retriever is None:
            _RUNTIME_CACHE["graph_retriever"] = pipeline.graph_retriever
    if graph_retriever is not None:
        _RUNTIME_CACHE["graph_retriever"] = graph_retriever


def _normalize_authorized_ids(
    authorized_patient_ids: Optional[List[str]],
) -> tuple[Optional[List[str]], Optional[Dict[str, Any]]]:
    if authorized_patient_ids is None:
        return None, None
    if not isinstance(authorized_patient_ids, list):
        return None, {
            "status": "rejected",
            "error_code": "INVALID_AUTHORIZATION_LIST",
            "message": "authorized_patient_ids must be a list of IDs matching SYN-XXX.",
        }
    normalized: List[str] = []
    for raw in authorized_patient_ids:
        val = str(raw or "").strip().upper()
        if not _VALID_ID_RE.match(val):
            return None, {
                "status": "rejected",
                "error_code": "INVALID_PATIENT_ID",
                "message": f"Invalid authorized patient ID format: '{raw}'. Expected SYN-XXX.",
            }
        if val not in normalized:
            normalized.append(val)
    return normalized, None


def _validate_single_id(raw_id: str, field_name: str = "report_id") -> tuple[Optional[str], Optional[Dict[str, Any]]]:
    cleaned = str(raw_id or "").strip().upper()
    if not _VALID_ID_RE.match(cleaned):
        return None, {
            "status": "rejected",
            "error_code": f"INVALID_{field_name.upper()}",
            "message": f"Invalid {field_name} '{raw_id}'. Expected strict format SYN-XXX (e.g., SYN-001).",
        }
    return cleaned, None


def _authorize_requested_ids(
    requested_ids: List[str],
    authorized_ids: Optional[List[str]],
) -> Optional[Dict[str, Any]]:
    if authorized_ids is None:
        return None
    if not authorized_ids:
        return {
            "status": "access_denied",
            "error_code": "EMPTY_AUTHORIZATION_SCOPE",
            "message": "Access denied: authorized_patient_ids is empty; no patient records are accessible.",
        }
    unauthorized = [pid for pid in requested_ids if pid not in authorized_ids]
    if unauthorized:
        return {
            "status": "access_denied",
            "error_code": "UNAUTHORIZED_PATIENT_ACCESS",
            "unauthorized_ids": unauthorized,
            "authorized_patient_ids": authorized_ids,
            "message": (
                f"Access denied: requested patient/report ID(s) {unauthorized} are outside "
                f"authorized scope {authorized_ids}."
            ),
        }
    return None


def _safe_excerpt(doc: Dict[str, Any], max_chars: int = 500) -> str:
    txt = (doc.get("original_text") or doc.get("text") or "").strip()
    return txt[:max_chars] + ("..." if len(txt) > max_chars else "")


def search_medical_reports(
    query: str,
    patient_id: Optional[str] = None,
    authorized_patient_ids: Optional[List[str]] = None,
    top_k: int = 5,
) -> Dict[str, Any]:
    """Search clinical reports using authorized Hybrid (Dense + BM25 + RRF + Reranker) retrieval & CRAG validation."""
    t0 = time.perf_counter()
    try:
        cleaned_query = validate_query(query, max_length=_MAX_MCP_QUERY_LEN)
    except RAGValidationError as exc:
        return {
            "tool": "search_medical_reports",
            "status": "rejected",
            "error_code": exc.code,
            "message": exc.message,
            "results": [],
        }

    if isinstance(top_k, bool) or not isinstance(top_k, int) or top_k < _MIN_TOP_K or top_k > _MAX_TOP_K:
        return {
            "tool": "search_medical_reports",
            "status": "rejected",
            "error_code": "INVALID_TOP_K",
            "message": f"top_k must be an integer between {_MIN_TOP_K} and {_MAX_TOP_K} (got {top_k!r}).",
            "results": [],
        }

    auth_list, auth_err = _normalize_authorized_ids(authorized_patient_ids)
    if auth_err:
        return {"tool": "search_medical_reports", "results": [], **auth_err}

    norm_pid: Optional[str] = None
    if patient_id is not None and str(patient_id).strip() != "":
        norm_pid, id_err = _validate_single_id(patient_id, field_name="patient_id")
        if id_err:
            return {"tool": "search_medical_reports", "results": [], **id_err}

    # Check both explicit patient_id and entities named inside the query against ACL
    graph_ref = _get_graph_retriever()
    query_entities = graph_ref.extract_entities(cleaned_query)
    for m in _IN_TEXT_ID_RE.findall(cleaned_query):
        up = m.upper()
        if up not in query_entities:
            query_entities.append(up)

    requested_entities = list(query_entities)
    if norm_pid and norm_pid not in requested_entities:
        requested_entities.append(norm_pid)

    acl_err = _authorize_requested_ids(requested_entities, auth_list)
    if acl_err:
        return {
            "tool": "search_medical_reports",
            "evidence_sufficient": False,
            "results": [],
            "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            **acl_err,
        }

    sec_decision = guard_inspect_query(
        cleaned_query,
        authorized_patient_ids=auth_list,
        explicit_patient_id=norm_pid,
    )
    if sec_decision.blocked:
        is_acl = sec_decision.risk_category == "cross_patient_acl"
        return {
            "tool": "search_medical_reports",
            "status": "access_denied" if is_acl else "rejected",
            "error_code": "UNAUTHORIZED_PATIENT_ACCESS" if is_acl else "SECURITY_GUARD_BLOCKED",
            "owasp_category": sec_decision.owasp_category,
            "risk_category": sec_decision.risk_category,
            "message": sec_decision.reason,
            "evidence_sufficient": False,
            "results": [],
            "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }

    pipeline = _get_pipeline()
    with contextlib.redirect_stdout(io.StringIO()):
        # If ACL is scoped to 1 patient and patient_id wasn't passed, lock retrieval to that patient
        effective_pid = norm_pid or (auth_list[0] if auth_list and len(auth_list) == 1 else None)
        docs = hybrid_search_tool(
            pipeline=pipeline,
            query=cleaned_query,
            top_k=top_k,
            patient_id=effective_pid,
            use_reranker=True,
        )
        if auth_list:
            # Strict patient ACL post-filter across multi-ID authorized lists
            auth_set = set(auth_list)
            docs = [
                d for d in docs
                if str(d.get("document_id", "")).strip().upper() in auth_set
            ]
        elif norm_pid:
            docs = _filter_by_patient_id(docs, norm_pid, limit=top_k)

        target_pids = requested_entities or ([norm_pid] if norm_pid else [])
        val_out = _get_evidence_subgraph().run(
            question=cleaned_query,
            retrieved_documents=docs,
            patient_ids=target_pids,
            authorized_patient_ids=auth_list or [],
            access_denied=False,
        )

    validated_docs = val_out.get("filtered_documents", [])
    validated_docs, _ = sanitize_retrieved_documents(validated_docs)
    evidence_sufficient = bool(val_out.get("evidence_sufficient"))
    report = val_out.get("validation_report") or {}

    if not evidence_sufficient or not validated_docs:
        return {
            "tool": "search_medical_reports",
            "status": "abstained",
            "abstained": True,
            "evidence_sufficient": False,
            "reason": report.get("reason") or "Insufficient grounded clinical evidence for this query.",
            "undocumented_topic_detected": bool(report.get("undocumented_topic_detected", False)),
            "results": [],
            "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }

    formatted = [
        {
            "chunk_id": d.get("chunk_id"),
            "document_id": d.get("document_id"),
            "section": d.get("section"),
            "relevance_score": round(float(d.get("relevance_score", 0.0) or 0.0), 4),
            "source_type": d.get("retrieval_method", "hybrid_search_rerank"),
            "excerpt": _safe_excerpt(d),
        }
        for d in validated_docs[:top_k]
    ]
    return {
        "tool": "search_medical_reports",
        "status": "ok",
        "abstained": False,
        "evidence_sufficient": True,
        "confidence": float(report.get("adjusted_confidence", report.get("top_score", 0.0)) or 0.0),
        "conflicts_detected": list(report.get("conflicts_detected") or []),
        "results_count": len(formatted),
        "results": formatted,
        "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
    }


def get_report_details(
    report_id: str,
    authorized_patient_ids: Optional[List[str]] = None,
) -> Dict[str, Any]:
    """Retrieve patient metadata, verified findings, organisms, and medications for a report ID."""
    t0 = time.perf_counter()
    norm_id, id_err = _validate_single_id(report_id, field_name="report_id")
    if id_err:
        return {"tool": "get_report_details", **id_err}

    auth_list, auth_err = _normalize_authorized_ids(authorized_patient_ids)
    if auth_err:
        return {"tool": "get_report_details", **auth_err}

    acl_err = _authorize_requested_ids([norm_id], auth_list)
    if acl_err:
        return {
            "tool": "get_report_details",
            "report_id": norm_id,
            "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            **acl_err,
        }

    gr = _get_graph_retriever()
    with contextlib.redirect_stdout(io.StringIO()):
        snap = gr.get_snapshot()
        use_neo4j = False
        try:
            use_neo4j = gr.conn.is_available()
        except Exception:
            use_neo4j = False

        patient = next((p for p in snap["nodes"]["Patient"] if p.get("id") == norm_id), None)
        report = next((r for r in snap["nodes"]["Report"] if r.get("patient_id") == norm_id), None)
        if not patient or not report:
            return {
                "tool": "get_report_details",
                "status": "abstained",
                "error_code": "REPORT_NOT_FOUND",
                "report_id": norm_id,
                "message": f"No clinical report found for identifier '{norm_id}'.",
                "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            }

        f_rows, _ = gr._query_findings([norm_id], [], use_neo4j=use_neo4j)
        o_rows, _ = gr._query_organisms([norm_id], use_neo4j=use_neo4j)
        m_rows, _ = gr._query_medications([norm_id], use_neo4j=use_neo4j)

    return {
        "tool": "get_report_details",
        "status": "ok",
        "report_id": norm_id,
        "data_source": "neo4j" if use_neo4j else "verified_graph_snapshot",
        "patient": {
            "patient_id": patient.get("id"),
            "name": patient.get("name"),
            "age": patient.get("age"),
            "sex": patient.get("sex"),
            "assessment_date": patient.get("assessment_date"),
            "facility": patient.get("facility"),
        },
        "report": {
            "report_id": report.get("id"),
            "report_type": report.get("type"),
        },
        "verified_findings": [
            {"section": r.get("section", ""), "description": r.get("description", "")}
            for r in f_rows
        ],
        "organisms_identified": [
            {
                "organism": r.get("organism", ""),
                "specimen": r.get("specimen", ""),
                "susceptibility": r.get("susceptibility", ""),
            }
            for r in o_rows
        ],
        "medications": [
            {
                "medication": r.get("medication", ""),
                "dosage": r.get("dosage", ""),
                "status": r.get("status", ""),
            }
            for r in m_rows
        ],
        "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
    }


def get_report_test_results(
    report_id: str,
    authorized_patient_ids: Optional[List[str]] = None,
) -> Dict[str, Any]:
    """Retrieve structured lab tests, vitals, reference ranges, and flags for an authorized report ID."""
    t0 = time.perf_counter()
    norm_id, id_err = _validate_single_id(report_id, field_name="report_id")
    if id_err:
        return {"tool": "get_report_test_results", "test_results": [], **id_err}

    auth_list, auth_err = _normalize_authorized_ids(authorized_patient_ids)
    if auth_err:
        return {"tool": "get_report_test_results", "test_results": [], **auth_err}

    acl_err = _authorize_requested_ids([norm_id], auth_list)
    if acl_err:
        return {
            "tool": "get_report_test_results",
            "report_id": norm_id,
            "test_results": [],
            "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            **acl_err,
        }

    gr = _get_graph_retriever()
    with contextlib.redirect_stdout(io.StringIO()):
        snap = gr.get_snapshot()
        patient = next((p for p in snap["nodes"]["Patient"] if p.get("id") == norm_id), None)
        if not patient:
            return {
                "tool": "get_report_test_results",
                "status": "abstained",
                "error_code": "REPORT_NOT_FOUND",
                "report_id": norm_id,
                "message": f"No clinical report found for identifier '{norm_id}'.",
                "test_results": [],
                "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            }
        use_neo4j = False
        try:
            use_neo4j = gr.conn.is_available()
        except Exception:
            use_neo4j = False
        t_rows, _ = gr._query_tests([norm_id], [], use_neo4j=use_neo4j)

    formatted_tests = [
        {
            "name": r.get("name"),
            "value": r.get("value"),
            "numeric_value": r.get("numeric_value"),
            "unit": r.get("unit", ""),
            "reference_range": r.get("reference_range", ""),
            "flag": r.get("flag", ""),
        }
        for r in t_rows
    ]
    return {
        "tool": "get_report_test_results",
        "status": "ok",
        "report_id": norm_id,
        "patient_name": patient.get("name"),
        "data_source": "neo4j" if use_neo4j else "verified_graph_snapshot",
        "test_count": len(formatted_tests),
        "test_results": formatted_tests,
        "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
    }


def create_medical_mcp_server() -> FastMCP:
    """Create and configure the read-only `Medical-RAG-Tools` FastMCP server."""
    server = FastMCP(SERVER_NAME)
    read_only_ann = ToolAnnotations(
        readOnlyHint=True,
        destructiveHint=False,
        idempotentHint=True,
        openWorldHint=False,
    )

    server.tool(
        name="search_medical_reports",
        description=(
            "Search authorized clinical medical reports using Hybrid Dense+BM25+RRF+CrossEncoder retrieval "
            "with strict patient-ID ACLs and automatic abstention on undocumented facts."
        ),
        annotations=read_only_ann,
    )(search_medical_reports)

    server.tool(
        name="get_report_details",
        description=(
            "Retrieve patient metadata, documented clinical findings, identified organisms, and medications "
            "for a single authorized report_id (SYN-XXX)."
        ),
        annotations=read_only_ann,
    )(get_report_details)

    server.tool(
        name="get_report_test_results",
        description=(
            "Retrieve structured laboratory measurements, vitals, reference intervals, and flags "
            "for a single authorized report_id (SYN-XXX)."
        ),
        annotations=read_only_ann,
    )(get_report_test_results)

    return server


if __name__ == "__main__":
    mcp_server = create_medical_mcp_server()
    mcp_server.run(transport="stdio")
