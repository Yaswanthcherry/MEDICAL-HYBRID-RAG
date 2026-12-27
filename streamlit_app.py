"""
Medical Hybrid RAG – Streamlit Clinical Assistant
===================================================
A modern, clinical-grade Hybrid Retrieval-Augmented Generation (RAG) assistant:
  • Dense Vector Search: FAISS (all-MiniLM-L6-v2)
  • Sparse Keyword Search: Okapi BM25
  • Fusion Engine: Reciprocal Rank Fusion (RRF)
  • Generative LLM: Groq (LLaMA 3.3 70B, LLaMA 3.1 8B, Mixtral)
  • Domain: Clinical Guidelines, Pharmacology, Protocols & Research
"""
from __future__ import annotations

import json
import os
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import streamlit as st
from dotenv import load_dotenv

# ── Path setup ────────────────────────────────────────────────────────────────
APP_DIR = Path(__file__).parent / "app"
sys.path.insert(0, str(APP_DIR))

load_dotenv()

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Medical Hybrid RAG | Clinical AI Assistant",
    page_icon="🏥",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Advanced Custom CSS ───────────────────────────────────────────────────────
st.markdown(
    """
<style>
    @import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@300;400;500;600;700;800&family=JetBrains+Mono:wght@400;500&display=swap');

    html, body, [class*="css"] {
        font-family: 'Plus Jakarta Sans', -apple-system, BlinkMacSystemFont, sans-serif;
    }

    code, pre {
        font-family: 'JetBrains Mono', monospace !important;
    }

    /* ── Dark Clinical Gradient ── */
    .stApp {
        background: radial-gradient(circle at 15% 15%, #0b1329 0%, #060a12 60%, #03060a 100%);
        color: #e2e8f0;
    }

    /* ── Sidebar ── */
    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #090f1d 0%, #050811 100%);
        border-right: 1px solid rgba(14, 165, 233, 0.15);
    }

    /* ── Hero Card ── */
    .hero-card {
        background: linear-gradient(135deg, rgba(14, 165, 233, 0.09) 0%, rgba(99, 102, 241, 0.09) 50%, rgba(16, 185, 129, 0.05) 100%);
        border: 1px solid rgba(56, 189, 248, 0.25);
        border-radius: 18px;
        padding: 1.6rem 2rem;
        margin-bottom: 1.2rem;
        box-shadow: 0 10px 30px -10px rgba(14, 165, 233, 0.2);
        backdrop-filter: blur(12px);
    }
    .hero-title-row {
        display: flex;
        align-items: center;
        justify-content: space-between;
        flex-wrap: wrap;
        gap: 12px;
    }
    .hero-title {
        font-size: 1.85rem;
        font-weight: 800;
        background: linear-gradient(135deg, #38bdf8 0%, #818cf8 50%, #34d399 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin: 0;
        letter-spacing: -0.02em;
    }
    .hero-subtitle {
        color: #94a3b8;
        font-size: 0.95rem;
        margin-top: 0.35rem;
        margin-bottom: 0;
        line-height: 1.5;
    }

    /* ── Clinical Notice Banner ── */
    .clinical-banner {
        background: rgba(245, 158, 11, 0.08);
        border-left: 4px solid #f59e0b;
        border-radius: 0 10px 10px 0;
        padding: 0.75rem 1.1rem;
        margin-bottom: 1.2rem;
        font-size: 0.83rem;
        color: #fbbf24;
        display: flex;
        align-items: center;
        gap: 10px;
    }

    /* ── Metric Card Grid ── */
    .metric-grid {
        display: grid;
        grid-template-columns: repeat(auto-fit, minmax(130px, 1fr));
        gap: 12px;
        margin-bottom: 1.2rem;
    }
    .stat-card {
        background: rgba(255, 255, 255, 0.03);
        border: 1px solid rgba(56, 189, 248, 0.15);
        border-radius: 12px;
        padding: 0.9rem;
        text-align: center;
        transition: transform 0.2s, border-color 0.2s;
    }
    .stat-card:hover {
        border-color: rgba(56, 189, 248, 0.4);
        transform: translateY(-2px);
    }
    .stat-value {
        font-size: 1.55rem;
        font-weight: 700;
        color: #38bdf8;
    }
    .stat-label {
        font-size: 0.74rem;
        font-weight: 500;
        color: #94a3b8;
        text-transform: uppercase;
        letter-spacing: 0.05em;
        margin-top: 4px;
    }

    /* ── Chat Messages ── */
    .chat-bubble-user {
        background: linear-gradient(135deg, rgba(99, 102, 241, 0.22) 0%, rgba(14, 165, 233, 0.15) 100%);
        border: 1px solid rgba(99, 102, 241, 0.35);
        border-radius: 14px 14px 4px 14px;
        padding: 1rem 1.25rem;
        margin-bottom: 0.8rem;
        color: #f1f5f9;
        font-size: 0.95rem;
    }
    .chat-bubble-assistant {
        background: rgba(15, 23, 42, 0.7);
        border: 1px solid rgba(56, 189, 248, 0.18);
        border-radius: 4px 14px 14px 14px;
        padding: 1.2rem 1.4rem;
        margin-bottom: 1.2rem;
        color: #e2e8f0;
        line-height: 1.7;
        font-size: 0.95rem;
        box-shadow: 0 4px 20px -4px rgba(0, 0, 0, 0.3);
    }
    .chat-meta-header {
        display: flex;
        align-items: center;
        justify-content: space-between;
        margin-bottom: 0.6rem;
        font-size: 0.75rem;
        font-weight: 600;
        letter-spacing: 0.04em;
    }
    .chat-meta-header.user { color: #a5b4fc; }
    .chat-meta-header.assistant { color: #38bdf8; }

    /* ── Pill Badges ── */
    .badge {
        display: inline-flex;
        align-items: center;
        gap: 5px;
        padding: 0.22rem 0.65rem;
        border-radius: 20px;
        font-size: 0.72rem;
        font-weight: 600;
        letter-spacing: 0.02em;
    }
    .badge-cyan { background: rgba(6, 182, 212, 0.15); color: #22d3ee; border: 1px solid rgba(6, 182, 212, 0.3); }
    .badge-indigo { background: rgba(99, 102, 241, 0.15); color: #a5b4fc; border: 1px solid rgba(99, 102, 241, 0.3); }
    .badge-emerald { background: rgba(16, 185, 129, 0.15); color: #34d399; border: 1px solid rgba(16, 185, 129, 0.3); }
    .badge-rose { background: rgba(244, 63, 94, 0.15); color: #fb7185; border: 1px solid rgba(244, 63, 94, 0.3); }
    .badge-amber { background: rgba(245, 158, 11, 0.15); color: #fbbf24; border: 1px solid rgba(245, 158, 11, 0.3); }

    /* ── Source Chunk Card ── */
    .source-box {
        background: rgba(15, 23, 42, 0.55);
        border: 1px solid rgba(56, 189, 248, 0.18);
        border-radius: 10px;
        padding: 0.85rem 1.1rem;
        margin-bottom: 0.75rem;
        font-size: 0.87rem;
        color: #cbd5e1;
        transition: border-color 0.2s;
    }
    .source-box:hover {
        border-color: rgba(56, 189, 248, 0.4);
    }
    .source-box-header {
        display: flex;
        align-items: center;
        justify-content: space-between;
        margin-bottom: 0.4rem;
        font-size: 0.76rem;
        font-weight: 600;
    }
    .source-title { color: #38bdf8; }
    .source-text {
        color: #94a3b8;
        font-size: 0.84rem;
        line-height: 1.55;
    }

    /* ── Quick Prompt Chips ── */
    .prompt-chip-container {
        display: flex;
        flex-wrap: wrap;
        gap: 8px;
        margin: 0.6rem 0 1.2rem 0;
    }

    /* ── Tab & Form Enhancements ── */
    .stTabs [data-baseweb="tab-list"] {
        background: rgba(255, 255, 255, 0.03);
        border-radius: 12px;
        gap: 6px;
        padding: 6px;
    }
    .stTabs [data-baseweb="tab"] {
        color: #94a3b8 !important;
        border-radius: 8px;
        font-weight: 500;
        padding: 0.5rem 1rem;
    }
    .stTabs [aria-selected="true"] {
        background: rgba(14, 165, 233, 0.18) !important;
        color: #38bdf8 !important;
        font-weight: 600;
    }

    /* ── Buttons ── */
    .stButton > button {
        border-radius: 9px !important;
        font-weight: 600 !important;
        transition: all 0.2s ease-in-out !important;
    }
    .stButton > button:hover {
        transform: translateY(-1px) !important;
        box-shadow: 0 4px 12px rgba(14, 165, 233, 0.25) !important;
    }

    /* ── Scrollbars ── */
    ::-webkit-scrollbar { width: 6px; height: 6px; }
    ::-webkit-scrollbar-track { background: transparent; }
    ::-webkit-scrollbar-thumb { background: rgba(56, 189, 248, 0.25); border-radius: 3px; }
    ::-webkit-scrollbar-thumb:hover { background: rgba(56, 189, 248, 0.45); }
</style>
""",
    unsafe_allow_html=True,
)


# ══════════════════════════════════════════════════════════════════════════════
#  Session State Initialization
# ══════════════════════════════════════════════════════════════════════════════

def _init_state():
    defaults = {
        "pipeline": None,
        "chat_history": [],
        "doc_count": 0,
        "chunk_count": 0,
        "ingested_files": [],
        "groq_api_key": os.getenv("GROQ_API_KEY", ""),
        "groq_model": "qwen/qwen3.8-27b",
        "retrieval_mode_radio": "🎯 Hybrid RRF + Reranker",
        "retrieval_mode": "hybrid_rrf_rerank",
        "top_k": 5,
        "dense_top_k": 10,
        "bm25_top_k": 10,
        "dense_weight": 0.5,
        "min_relevance_threshold": 0.0,
        "temperature": 0.2,
        "max_tokens": 1024,
        "rrf_k": 60,
        "pipeline_ready": False,
        "last_sources": [],
        "pending_prompt": None,
        "use_rewriter": True,
        "use_multi_query": False,
        "use_reranker": True,
        "use_hyde": False,
        "use_adaptive_rag": False,
        "use_graph_rag": False,
        "use_agentic_rag": False,
        "agentic_mode": "rule",
        "use_multi_agent_rag": False,
        "use_parallel_graph": True,
        "thread_id": "medical_session_001",
        "require_human_review": False,
        "authorized_patients_input": "",
        "pending_hitl_review": None,
        "use_semantic_cache": True,
        "use_mcp_inspector": False,
        "mcp_tools_cache": [],
        "mcp_audit_log": [],
        "chunking_strategy": "fixed",
        "chunking_strategy_select": "📏 Fixed-Size (768 chars / 128 overlap)",
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v

_init_state()


# ══════════════════════════════════════════════════════════════════════════════
#  Model & Pipeline Builders
# ══════════════════════════════════════════════════════════════════════════════

@st.cache_resource(show_spinner=False)
def _get_embedding_model(model_name: str = "all-MiniLM-L6-v2"):
    from sentence_transformers import SentenceTransformer
    return SentenceTransformer(model_name)


@st.cache_resource(show_spinner=False)
def _get_cross_encoder_model(model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"):
    from sentence_transformers import CrossEncoder
    return CrossEncoder(model_name)


def init_rag_pipeline(
    api_key: str,
    model: str,
    top_k: int,
    temp: float,
    max_tok: int,
    rrf_k: int,
):
    from vectorstore.faiss_store import FAISSVectorStore
    from llm.groq_llm import GroqLLM
    from retrieval.reranker import CrossEncoderReranker
    from retrieval.retrieval_config import RetrievalConfig
    from rag.pipeline import RAGPipeline
    from cache.semantic_cache import SemanticCache
    from monitoring.rag_logger import RAGObservabilityLogger

    vector_store = FAISSVectorStore()
    vector_store._model = _get_embedding_model("all-MiniLM-L6-v2")

    # Attempt to load previously persisted index if available
    try:
        vector_store.load()
    except Exception:
        pass

    llm = None
    if api_key and api_key.strip():
        llm = GroqLLM(
            api_key=api_key.strip(),
            model=model,
            temperature=temp,
            max_tokens=max_tok,
        )

    reranker = CrossEncoderReranker(model=_get_cross_encoder_model())
    thresh = (
        st.session_state.min_relevance_threshold
        if st.session_state.min_relevance_threshold > 0
        else None
    )
    cfg = RetrievalConfig(
        mode=st.session_state.retrieval_mode,
        dense_top_k=st.session_state.dense_top_k,
        bm25_top_k=st.session_state.bm25_top_k,
        final_top_k=top_k,
        dense_weight=st.session_state.dense_weight,
        bm25_weight=round(1.0 - st.session_state.dense_weight, 2),
        rrf_k=rrf_k,
        min_relevance_threshold=thresh,
        rerank_enabled=(st.session_state.retrieval_mode == "hybrid_rrf_rerank" or st.session_state.use_reranker),
        rerank_top_k=top_k,
    )

    cache = SemanticCache(
        embed_fn=vector_store._embed,
        similarity_threshold=0.90,
        ttl_seconds=3600.0,
        max_size=256,
    )
    obs_logger = RAGObservabilityLogger()

    pipeline = RAGPipeline(
        vector_store=vector_store,
        llm=llm,
        top_k=top_k,
        rrf_k=rrf_k,
        reranker=reranker,
        chunking_strategy=st.session_state.chunking_strategy,
        retrieval_config=cfg,
        cache=cache,
        logger=obs_logger,
    )

    # Sync BM25 if persisted documents were restored.
    # BM25 is purely in-memory and is never saved to disk, so it must be
    # rebuilt from the vector store's document list on every pipeline init.
    if vector_store.document_count > 0:
        pipeline.bm25_retriever.index_documents(vector_store._documents)
        st.session_state.chunk_count = vector_store.document_count
        sources = {doc.get("source", "unknown") for doc in vector_store._documents}
        st.session_state.ingested_files = sorted(list(sources))
        st.session_state.doc_count = len(st.session_state.ingested_files)

    st.session_state.pipeline = pipeline
    st.session_state.pipeline_ready = True
    return pipeline


# Auto-initialize remote FastAPI bridge OR local in-process pipeline
from services.ui_api_client import RemoteRAGClient, get_remote_api_config, is_production_env

_remote_cfg = get_remote_api_config()
if _remote_cfg["enabled"]:
    st.session_state.remote_mode = True
    st.session_state.remote_api_url = _remote_cfg["api_url"]
    if not st.session_state.pipeline_ready:
        try:
            _rc = RemoteRAGClient()
            _ready_res = _rc.check_ready()
            _vs_info = (_ready_res.get("data") or {}).get("checks", {}).get("vector_store", {})
            st.session_state.chunk_count = int(_vs_info.get("indexed_chunks", 0) or 0)
        except Exception:
            pass
        st.session_state.pipeline_ready = True
else:
    st.session_state.remote_mode = False
    if not st.session_state.pipeline_ready and st.session_state.groq_api_key:
        try:
            init_rag_pipeline(
                st.session_state.groq_api_key,
                st.session_state.groq_model,
                st.session_state.top_k,
                st.session_state.temperature,
                st.session_state.max_tokens,
                st.session_state.rrf_k,
            )
        except Exception:
            pass


def ingest_files_to_pipeline(files_to_process, pipeline, strategy: str = "fixed", reset_index: bool = False):
    total_chunks = 0
    new_filenames = []
    all_chunks: List[Dict[str, Any]] = []
    all_parents: Dict[str, Dict[str, Any]] = {}

    with tempfile.TemporaryDirectory() as tmpdir:
        for uf in files_to_process:
            dest = os.path.join(tmpdir, uf.name)
            with open(dest, "wb") as f:
                f.write(uf.getbuffer())
            try:
                chunks, parents = pipeline.chunk_path(dest, chunking_strategy=strategy)
                for c in chunks:
                    c["source"] = uf.name
                for p in parents.values():
                    p["source"] = uf.name
                all_chunks.extend(chunks)
                all_parents.update(parents)
                total_chunks += len(chunks)
                new_filenames.append(uf.name)
            except Exception as e:
                st.warning(f"Could not parse **{uf.name}**: {e}")

    if all_chunks:
        pipeline.chunking_strategy = strategy
        pipeline.ingest_chunks(all_chunks, parent_store=all_parents, reset_index=reset_index)
        st.session_state.chunk_count = pipeline.vector_store.document_count
        if reset_index:
            st.session_state.ingested_files = sorted(list(set(new_filenames)))
        else:
            for name in new_filenames:
                if name not in st.session_state.ingested_files:
                    st.session_state.ingested_files.append(name)
        st.session_state.doc_count = len(st.session_state.ingested_files)

    return total_chunks, new_filenames


def ingest_local_data_dir(pipeline, strategy: str = "fixed", reset_index: bool = True):
    """Index all documents in the local data/ folder using the selected chunking strategy."""
    data_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "data"))
    if not os.path.exists(data_dir):
        return 0, []

    chunks = pipeline.ingest(data_dir, chunking_strategy=strategy, reset_index=reset_index)
    st.session_state.chunk_count = pipeline.vector_store.document_count
    sources = {os.path.basename(doc.get("source", "")) for doc in pipeline.vector_store._documents}
    st.session_state.ingested_files = sorted(list(sources))
    st.session_state.doc_count = len(st.session_state.ingested_files)
    return len(chunks), st.session_state.ingested_files


# ══════════════════════════════════════════════════════════════════════════════
#  Sidebar Controls
# ══════════════════════════════════════════════════════════════════════════════

with st.sidebar:
    st.markdown(
        """
        <div style="display:flex;align-items:center;gap:12px;margin-bottom:0.8rem;">
            <div style="font-size:2.2rem;background:rgba(56,189,248,0.15);padding:8px 12px;border-radius:12px;border:1px solid rgba(56,189,248,0.3);">🏥</div>
            <div>
                <div style="font-weight:800;font-size:1.15rem;color:#38bdf8;letter-spacing:-0.02em;">Medical Hybrid RAG</div>
                <div style="font-size:0.75rem;color:#94a3b8;font-weight:500;">Clinical Retrieval & Synthesis</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Status Pill
    if st.session_state.pipeline_ready:
        status_html = '<span class="badge badge-emerald">● Pipeline Ready</span>'
    else:
        status_html = '<span class="badge badge-amber">○ Awaiting Setup</span>'
    
    st.markdown(f"<div style='margin-bottom:1rem;'>{status_html}</div>", unsafe_allow_html=True)

    # ── Section 1: LLM Engine ────────────────────────────────────────────────
    with st.expander("⚡ LLM & Inference Engine", expanded=not st.session_state.pipeline_ready):
        if st.session_state.get("remote_mode"):
            st.info(f"🌐 Split Backend Active: `{st.session_state.get('remote_api_url')}`")
            if st.button("🔄 Check Backend Readiness", use_container_width=True):
                try:
                    _rc_status = RemoteRAGClient().check_ready()
                    _vs = (_rc_status.get("data") or {}).get("checks", {}).get("vector_store", {})
                    st.session_state.chunk_count = int(_vs.get("indexed_chunks", 0) or 0)
                    if _rc_status.get("ok"):
                        st.success(f"✅ FastAPI ready (`{st.session_state.chunk_count}` chunks indexed)")
                    else:
                        st.warning(f"Backend returned HTTP {_rc_status.get('status_code')}: index empty or warming up.")
                except Exception as exc:
                    st.error(f"Backend check failed: {exc}")
        elif is_production_env():
            st.info("🔒 `APP_ENV=production` — LLM & API keys are managed via server environment variables.")
            api_key_input = st.session_state.groq_api_key
            if st.button("🚀 Reconnect Managed Engine", use_container_width=True):
                if not api_key_input.strip():
                    st.error("GROQ_API_KEY is not set in server environment.")
                else:
                    with st.spinner("Connecting to Groq & Initializing FAISS..."):
                        try:
                            init_rag_pipeline(
                                api_key_input,
                                st.session_state.groq_model,
                                st.session_state.top_k,
                                st.session_state.temperature,
                                st.session_state.max_tokens,
                                st.session_state.rrf_k,
                            )
                            st.success("✅ Engine connected & ready!")
                        except Exception as e:
                            st.error(f"Connection error: {e}")
        else:
            api_key_input = st.text_input(
                "Groq API Key",
                value=st.session_state.groq_api_key,
                type="password",
                placeholder="gsk_...",
                help="Free instant key available at console.groq.com",
            )
            st.session_state.groq_api_key = api_key_input

            from llm.groq_llm import GroqLLM
            model_options = GroqLLM.get_available_chat_models(api_key_input)
            if st.session_state.groq_model not in model_options:
                st.session_state.groq_model = model_options[0]

            selected_model = st.selectbox(
                "Model Architecture",
                options=model_options,
                index=model_options.index(st.session_state.groq_model) if st.session_state.groq_model in model_options else 0,
                help="Models discovered dynamically from your Groq account.",
            )
            st.session_state.groq_model = selected_model

            if st.button("🚀 Apply / Reconnect Engine", use_container_width=True):
                if not api_key_input.strip():
                    st.error("Please enter a valid Groq API key.")
                else:
                    with st.spinner("Connecting to Groq & Initializing FAISS..."):
                        try:
                            init_rag_pipeline(
                                api_key_input,
                                selected_model,
                                st.session_state.top_k,
                                st.session_state.temperature,
                                st.session_state.max_tokens,
                                st.session_state.rrf_k,
                            )
                            st.success("✅ Engine connected & ready!")
                        except Exception as e:
                            st.error(f"Connection error: {e}")

    # ── Section 2: Retrieval Strategy ────────────────────────────────────────
    with st.expander("🔀 Retrieval Optimization & Tuning", expanded=True):
        MODE_OPTIONS = [
            "🎯 Hybrid RRF + Reranker",
            "🔀 Hybrid RRF",
            "⚖️ Hybrid Weighted (Alpha)",
            "🧠 Dense Semantic Only (FAISS)",
            "🔤 BM25 Keyword Only",
        ]
        MODE_MAP = {
            "🎯 Hybrid RRF + Reranker": "hybrid_rrf_rerank",
            "🔀 Hybrid RRF": "hybrid_rrf",
            "⚖️ Hybrid Weighted (Alpha)": "hybrid_weighted",
            "🧠 Dense Semantic Only (FAISS)": "dense",
            "🔤 BM25 Keyword Only": "bm25",
        }

        selected_mode_label = st.radio(
            "Retrieval Mode",
            options=MODE_OPTIONS,
            key="retrieval_mode_radio",
            help="Choose between single-path retrieval, weighted score fusion, RRF, or RRF + Cross-Encoder Reranker.",
        )
        st.session_state.retrieval_mode = MODE_MAP.get(selected_mode_label, "hybrid_rrf_rerank")

        col1, col2 = st.columns(2)
        with col1:
            st.session_state.top_k = st.slider("Final Top-K", 1, 15, st.session_state.top_k)
        with col2:
            st.session_state.rrf_k = st.slider("RRF k Constant", 10, 100, st.session_state.rrf_k, 5)

        cand_depth = st.slider(
            "Candidate / Rerank Pool Depth",
            min_value=5,
            max_value=25,
            value=st.session_state.dense_top_k,
            step=5,
            help="Number of candidates retrieved from Dense & BM25 before fusion/reranking (e.g. retrieve 15 -> rerank Top-K).",
        )
        st.session_state.dense_top_k = cand_depth
        st.session_state.bm25_top_k = cand_depth

        col_w, col_t = st.columns(2)
        with col_w:
            st.session_state.dense_weight = st.slider(
                "Dense Alpha (Weighted)",
                min_value=0.0,
                max_value=1.0,
                value=st.session_state.dense_weight,
                step=0.1,
                help="alpha weight for dense normalized score; BM25 receives (1 - alpha).",
            )
        with col_t:
            st.session_state.min_relevance_threshold = st.slider(
                "Min Relevance Filter",
                min_value=0.0,
                max_value=0.80,
                value=st.session_state.min_relevance_threshold,
                step=0.05,
                help="Filter chunks below normalized [0, 1] relevance threshold (0.00 = disabled). Triggers safe abstention if 0 chunks remain.",
            )

        col3, col4 = st.columns(2)
        with col3:
            st.session_state.temperature = st.slider(
                "Temperature", 0.0, 1.0, st.session_state.temperature, 0.05
            )
        with col4:
            st.session_state.max_tokens = st.slider(
                "Max Tokens", 256, 4096, st.session_state.max_tokens, 128
            )

        if st.session_state.pipeline:
            from retrieval.retrieval_config import RetrievalConfig
            st.session_state.pipeline.top_k = st.session_state.top_k
            st.session_state.pipeline.hybrid_retriever.rrf_k = st.session_state.rrf_k
            st.session_state.pipeline.retrieval_config = RetrievalConfig(
                mode=st.session_state.retrieval_mode,
                dense_top_k=st.session_state.dense_top_k,
                bm25_top_k=st.session_state.bm25_top_k,
                final_top_k=st.session_state.top_k,
                dense_weight=st.session_state.dense_weight,
                bm25_weight=round(1.0 - st.session_state.dense_weight, 2),
                rrf_k=st.session_state.rrf_k,
                min_relevance_threshold=(
                    st.session_state.min_relevance_threshold
                    if st.session_state.min_relevance_threshold > 0
                    else None
                ),
                rerank_enabled=(
                    st.session_state.retrieval_mode == "hybrid_rrf_rerank"
                    or st.session_state.use_reranker
                ),
                rerank_top_k=st.session_state.top_k,
            )
            if st.session_state.pipeline.llm:
                st.session_state.pipeline.llm.model = st.session_state.groq_model
                st.session_state.pipeline.llm.temperature = st.session_state.temperature
                st.session_state.pipeline.llm.max_tokens = st.session_state.max_tokens

    # ── Section 2b: Phase 3 Query Intelligence ───────────────────────────────
    with st.expander("🧠 Phase 3 Query Intelligence", expanded=True):
        st.toggle(
            "✍️ Query Rewriting",
            key="use_rewriter",
            help="Translates vague/layman queries (e.g. 'heart pumping %') into clinical terms (e.g. 'LVEF').",
        )
        st.toggle(
            "🔀 Multi-Query Expansion (RRF)",
            key="use_multi_query",
            help="Generates 3–4 clinical search perspectives, runs Hybrid search on each, and fuses via RRF.",
        )
        st.toggle(
            "🎯 Cross-Encoder Reranker",
            key="use_reranker",
            help="Re-scores top RRF candidates with cross-encoder/ms-marco-MiniLM-L-6-v2 before generation.",
        )
        st.toggle(
            "🧪 HyDE (Hypothetical Doc)",
            key="use_hyde",
            help="Generates a hypothetical clinical excerpt for dense search only (never passed to final LLM prompt).",
        )

    # ── Section 2b2: Day 8 Adaptive & Corrective RAG ─────────────────────────
    with st.expander("🧭 Adaptive & Corrective RAG (Day 8)", expanded=True):
        st.toggle(
            "🧭 Enable Adaptive / Corrective RAG",
            key="use_adaptive_rag",
            help="Routes queries dynamically (general / medical_record / multi_hop / unknown), evaluates retrieved evidence quality, performs max 1 corrective rewrite retry if ambiguous/incorrect, and safely abstains on gaps.",
        )

    # ── Section 2b3: Day 9 GraphRAG (Neo4j / Knowledge Graph) ────────────────
    with st.expander("🕸️ GraphRAG & Knowledge Graph (Day 9)", expanded=False):
        st.toggle(
            "🕸️ Enable GraphRAG (Neo4j / Snapshot)",
            key="use_graph_rag",
            help="Combines structured Patient->Report->Test/Finding/Organism/Medication Cypher traversal with Hybrid RAG for ranking, comparisons, and relationship queries.",
        )
        p_inst_g = st.session_state.get("pipeline")
        if p_inst_g and getattr(p_inst_g, "graph_retriever", None):
            g_stat = p_inst_g.graph_retriever.status()
            if g_stat.get("available"):
                st.success(f"Neo4j Connected (`{g_stat.get('uri_masked', 'neo4j')}`)")
            else:
                st.info("Offline Snapshot Mode (`scratch/medical_graph_snapshot.json`)")
            st_counts = g_stat.get("stats", {})
            if st_counts:
                st.caption(
                    f"Nodes: Patient={st_counts.get('Patient', 0)} · Test={st_counts.get('Test', 0)} · "
                    f"Finding={st_counts.get('Finding', 0)} · Organism={st_counts.get('Organism', 0)} · "
                    f"Med={st_counts.get('Medication', 0)} · Edges={st_counts.get('relationships', 0)}"
                )
            if st.button("🔄 Sync / Rebuild Medical Graph", use_container_width=True):
                from graph.build_graph import build_medical_graph
                with st.spinner("Building medical knowledge graph..."):
                    b_res = build_medical_graph(conn=p_inst_g.graph_retriever.conn)
                    p_inst_g.graph_retriever._snapshot_cache = b_res["graph_data"]
                st.toast(f"Graph ready ({b_res['sync'].get('mode', 'snapshot')})")
                st.rerun()

    # ── Section 2b4: Day 10 Agentic RAG & Tool Calling ──────────────────────
    with st.expander("🤖 Agentic RAG & Tool Calling (Day 10)", expanded=False):
        st.toggle(
            "🤖 Enable Agentic RAG (Tool Calling)",
            key="use_agentic_rag",
            help="Stateful MedicalRAGAgent selecting across vector_search, bm25_search, hybrid_search, and graph_search with max_retries=1 and max_tool_calls=2.",
        )
        st.radio(
            "Tool Selection Mode",
            options=["rule", "llm_tool_calling"],
            format_func=lambda x: "📐 Rule-Based Decision Engine" if x == "rule" else "🧠 LLM Tool Calling (Groq + Rule Fallback)",
            key="agentic_mode",
        )

    # ── Section 2b5: Day 11 Multi-Agent LangGraph, Day 12 Memory/HITL, Day 13 Parallel Subgraphs ──
    with st.expander("🧩 Multi-Agent LangGraph & Parallel Subgraphs (Days 11–13)", expanded=False):
        st.toggle(
            "🧩 Enable Multi-Agent LangGraph",
            key="use_multi_agent_rag",
            help="Supervisor -> Retrieval/Parallel Subgraph -> Analysis -> Response StateGraph with MemorySaver checkpointing.",
        )
        st.toggle(
            "⚡ Parallel Fan-Out Subgraph (Day 13)",
            key="use_parallel_graph",
            help="When enabled, fans out Dense, BM25, and Graph branches concurrently with RRF + Rerank fan-in, conditional routing, and node error recovery.",
        )
        st.text_input(
            "Session Thread ID",
            key="thread_id",
            help="Conversation memory & LangGraph checkpoints are strictly isolated per thread_id.",
        )
        st.text_input(
            "Authorized Patient IDs (optional, comma-separated)",
            key="authorized_patients_input",
            placeholder="e.g. SYN-001 (leave blank for unrestricted)",
            help="Enforces strict patient-ID authorization across follow-up turns.",
        )
        st.toggle(
            "🩺 Require Human Review before Export (HITL)",
            key="require_human_review",
            help="Pauses LangGraph at `human_review` via interrupt() for explicit clinician Approve/Reject.",
        )
        p_inst_m = st.session_state.get("pipeline")
        if p_inst_m and getattr(p_inst_m, "multi_agent", None):
            tid_now = st.session_state.thread_id or "medical_session_001"
            ckpt_info = p_inst_m.multi_agent.get_checkpoint_state(tid_now)
            mem_snap = p_inst_m.multi_agent.memory.get_thread_snapshot(tid_now)
            st.caption(
                f"Thread `{tid_now}` · Turns: `{mem_snap['turn_count']}` · "
                f"Active Patients: `{mem_snap['active_patient_ids'] or ['none']}` · "
                f"Approval: `{ckpt_info.get('approval_status', 'not_required')}`"
            )
            if st.button("🧹 Reset Thread Memory", use_container_width=True):
                p_inst_m.multi_agent.memory.clear_thread(tid_now)
                st.session_state.pending_hitl_review = None
                st.toast(f"Cleared memory for thread '{tid_now}'.")
                st.rerun()

    # ── Section 2c: Day 7 Production Cache & Telemetry ───────────────────────
    with st.expander("⚡ Production Cache & Telemetry", expanded=False):
        st.toggle(
            "⚡ Enable Semantic Cache",
            key="use_semantic_cache",
            help="Reuses verified answers for semantically similar queries (0.90 threshold) with patient-ID & corpus isolation.",
        )
        p_inst = st.session_state.get("pipeline")
        c_stats = p_inst.cache.stats() if (p_inst and getattr(p_inst, "cache", None)) else {"hit_rate": 0.0, "size": 0, "cache_hits": 0, "cache_misses": 0}
        l_stats = p_inst.logger.get_summary() if (p_inst and getattr(p_inst, "logger", None)) else {"p95_total_ms": 0.0, "request_count": 0}
        c_m1, c_m2 = st.columns(2)
        c_m1.metric("Cache Hit Rate", f"{c_stats['hit_rate']*100:.0f}%")
        c_m2.metric("P95 Latency", f"{l_stats['p95_total_ms']:.0f} ms")
        st.caption(f"Entries: `{c_stats['size']}` · Requests logged: `{l_stats['request_count']}` (PHI-redacted)")
        if st.button("🧹 Clear Semantic Cache", use_container_width=True):
            if p_inst and getattr(p_inst, "cache", None):
                p_inst.cache.clear()
                st.toast("Semantic cache cleared.")
                st.rerun()

    # ── Section 2d: Day 15 Developer MCP Tool Discovery & Audit Inspector ────
    with st.expander("🔌 Developer MCP Inspector (Day 15)", expanded=False):
        st.toggle(
            "🔌 Enable Developer MCP Trace",
            key="use_mcp_inspector",
            help="Off by default in clinical mode. Inspect read-only `Medical-RAG-Tools` MCP tools (`stdio`) and invocation audit logs.",
        )
        if st.session_state.get("use_mcp_inspector", False):
            st.caption("Connects via `stdio` to `app/mcp/medical_mcp_server.py` (read-only, ACL-scoped).")
            mcp_c1, mcp_c2 = st.columns(2)
            if mcp_c1.button("🔍 Discover Tools", use_container_width=True):
                try:
                    root_str = str(Path(__file__).parent)
                    if root_str not in sys.path:
                        sys.path.insert(0, root_str)
                    from app.mcp.medical_mcp_client import MedicalMCPClient
                    client = MedicalMCPClient(python_executable=sys.executable)
                    tools_found = client.discover_tools_sync(timeout_seconds=30.0)
                    st.session_state.mcp_tools_cache = tools_found
                    st.session_state.mcp_audit_log = (st.session_state.get("mcp_audit_log") or []) + client.audit_log
                    st.toast(f"Discovered {len(tools_found)} read-only MCP tools.")
                except Exception as exc:
                    st.error(f"MCP discovery failed: {exc}")
            mcp_pid_probe = st.text_input("Probe Report ID", value="SYN-001", key="mcp_probe_id")
            if mcp_c2.button("🧪 Probe Tests", use_container_width=True):
                try:
                    root_str = str(Path(__file__).parent)
                    if root_str not in sys.path:
                        sys.path.insert(0, root_str)
                    from app.mcp.medical_mcp_client import MedicalMCPClient
                    raw_auth_m = (st.session_state.get("authorized_patients_input") or "").strip()
                    auth_m = [p.strip().upper() for p in raw_auth_m.split(",") if p.strip()] if raw_auth_m else None
                    client = MedicalMCPClient(python_executable=sys.executable)
                    probe_res = client.invoke_tool_sync(
                        "get_report_test_results",
                        {"report_id": mcp_pid_probe, "authorized_patient_ids": auth_m},
                        timeout_seconds=45.0,
                    )
                    st.session_state.mcp_audit_log = (st.session_state.get("mcp_audit_log") or []) + client.audit_log
                    st.json(probe_res, expanded=False)
                except Exception as exc:
                    st.error(f"MCP probe failed: {exc}")
            if st.session_state.get("mcp_tools_cache"):
                st.markdown("**Discovered MCP Tools:**")
                for mt in st.session_state.mcp_tools_cache:
                    st.markdown(f"- `{mt['name']}` ({', '.join(mt.get('properties', []))}) · schema_valid=`{mt.get('schema_valid')}`")
            if st.session_state.get("mcp_audit_log"):
                st.markdown(f"**MCP Audit Log (`{len(st.session_state.mcp_audit_log)}` events):**")
                st.json(st.session_state.mcp_audit_log[-8:], expanded=False)

    # ── Section 3: Knowledge Base & Ingestion ────────────────────────────────
    with st.expander("📚 Knowledge Base & Data", expanded=True):
        CHUNKING_LABELS = {
            "📏 Fixed-Size (768 chars / 128 overlap)": "fixed",
            "🌳 Parent-Child (1600 / 350 chars)": "parent_child",
            "🧠 Contextual Retrieval (LLM Header)": "contextual",
            "🔬 Semantic (Embedding + Table-Safe)": "semantic",
        }
        selected_chunking_label = st.selectbox(
            "Chunking Strategy",
            options=list(CHUNKING_LABELS.keys()),
            key="chunking_strategy_select",
            help="Select how documents are segmented during ingestion. Re-index after changing strategy.",
        )
        st.session_state.chunking_strategy = CHUNKING_LABELS.get(selected_chunking_label, "fixed")
        if st.session_state.pipeline:
            st.session_state.pipeline.chunking_strategy = st.session_state.chunking_strategy

        # 1-Click Load Bundled Clinical Documents
        if st.button("📥 Index Bundled Clinical Data", use_container_width=True, help="Re-index bundled clinical data using the selected chunking strategy"):
            if st.session_state.get("remote_mode"):
                with st.spinner(f"Indexing bundled clinical data via FastAPI ({st.session_state.chunking_strategy})..."):
                    try:
                        rep = RemoteRAGClient().ingest_paths(
                            paths=[str(Path(__file__).parent / "data")],
                            chunking_strategy=st.session_state.chunking_strategy,
                            reset_index=True,
                        )
                        st.session_state.chunk_count = int(rep.get("total_chunks", 0) or 0)
                        st.session_state.doc_count = int(rep.get("files_processed", 0) or 0)
                        st.success(f"Remote FastAPI indexed {st.session_state.chunk_count} chunks!")
                        st.rerun()
                    except Exception as exc:
                        st.error(f"Remote ingestion failed: {exc}")
            else:
                if not st.session_state.pipeline_ready:
                    if st.session_state.groq_api_key:
                        init_rag_pipeline(
                            st.session_state.groq_api_key,
                            st.session_state.groq_model,
                            st.session_state.top_k,
                            st.session_state.temperature,
                            st.session_state.max_tokens,
                            st.session_state.rrf_k,
                        )
                    else:
                        st.warning("Please enter your Groq API key first.")
                if st.session_state.pipeline_ready:
                    with st.spinner(f"Indexing bundled clinical guidelines ({st.session_state.chunking_strategy})..."):
                        n_chunks, files = ingest_local_data_dir(
                            st.session_state.pipeline,
                            strategy=st.session_state.chunking_strategy,
                            reset_index=True,
                        )
                    if n_chunks:
                        st.success(f"Indexed {n_chunks} chunks from {len(files)} reference documents using '{st.session_state.chunking_strategy}'!")
                        st.rerun()

        st.caption("Upload Custom Documents (PDF, DOCX, TXT, MD):")
        uploaded_files = st.file_uploader(
            "Upload files",
            type=["pdf", "docx", "txt", "md"],
            accept_multiple_files=True,
            label_visibility="collapsed",
        )
        if uploaded_files and st.button("📤 Ingest Uploaded Files", use_container_width=True):
            if not st.session_state.pipeline_ready:
                st.error("Please configure the pipeline first.")
            else:
                with st.spinner(f"Processing & embedding chunks ({st.session_state.chunking_strategy})..."):
                    n_chunks, f_names = ingest_files_to_pipeline(
                        uploaded_files,
                        st.session_state.pipeline,
                        strategy=st.session_state.chunking_strategy,
                        reset_index=False,
                    )
                if n_chunks:
                    st.success(f"Successfully added {n_chunks} chunks from {len(f_names)} file(s)!")
                    st.rerun()

        # Knowledge Base Summary
        st.markdown(
            f"""
            <div style="background:rgba(255,255,255,0.03);border:1px solid rgba(56,189,248,0.15);border-radius:10px;padding:0.8rem;margin:0.8rem 0;">
                <div style="display:flex;justify-content:space-between;font-size:0.82rem;margin-bottom:4px;">
                    <span style="color:#94a3b8;">Documents:</span>
                    <strong style="color:#38bdf8;">{st.session_state.doc_count}</strong>
                </div>
                <div style="display:flex;justify-content:space-between;font-size:0.82rem;">
                    <span style="color:#94a3b8;">Indexed Chunks:</span>
                    <strong style="color:#34d399;">{st.session_state.chunk_count}</strong>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        if st.session_state.ingested_files:
            with st.expander("📄 Loaded Files"):
                for fn in st.session_state.ingested_files:
                    st.markdown(f"• `{fn}`")

    # ── Section 4: Utilities ─────────────────────────────────────────────────
    st.divider()
    col_u1, col_u2 = st.columns(2)
    with col_u1:
        if st.button("🗑️ Clear Chat", use_container_width=True):
            st.session_state.chat_history = []
            st.session_state.last_sources = []
            st.rerun()
    with col_u2:
        if st.button("🔄 Reset All", use_container_width=True):
            st.session_state.chat_history = []
            st.session_state.doc_count = 0
            st.session_state.chunk_count = 0
            st.session_state.ingested_files = []
            st.session_state.last_sources = []
            st.session_state.pipeline = None
            st.session_state.pipeline_ready = False
            st.rerun()


# ══════════════════════════════════════════════════════════════════════════════
#  Main Application Canvas
# ══════════════════════════════════════════════════════════════════════════════

# Hero Header
st.markdown(
    """
    <div class="hero-card">
        <div class="hero-title-row">
            <div>
                <h1 class="hero-title">🏥 Medical Hybrid RAG Assistant</h1>
                <p class="hero-subtitle">Dense Semantic Search (FAISS) + Sparse Lexical Matching (BM25) fused via Reciprocal Rank Fusion</p>
            </div>
            <div style="display:flex;gap:8px;flex-wrap:wrap;">
                <span class="badge badge-cyan">FAISS FlatL2</span>
                <span class="badge badge-indigo">Okapi BM25</span>
                <span class="badge badge-emerald">RRF Fused</span>
                <span class="badge badge-amber">Groq Accelerated</span>
            </div>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

# Clinical Safety Notice Banner
st.markdown(
    """
    <div class="clinical-banner">
        <span style="font-size:1.2rem;">⚠️</span>
        <div>
            <strong>Clinical & Research Decision Support Notice:</strong>
            This assistant is engineered for medical literature analysis, research synthesis, and clinical protocol navigation.
            It does not constitute formal medical diagnosis or emergency advice. Always cross-reference with licensed healthcare professionals.
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

# Stat Cards
col_s1, col_s2, col_s3, col_s4 = st.columns(4)
with col_s1:
    st.markdown(
        f"""<div class="stat-card">
            <div class="stat-value">{st.session_state.doc_count}</div>
            <div class="stat-label">Active Documents</div>
        </div>""",
        unsafe_allow_html=True,
    )
with col_s2:
    st.markdown(
        f"""<div class="stat-card">
            <div class="stat-value">{st.session_state.chunk_count}</div>
            <div class="stat-label">Indexed Chunks</div>
        </div>""",
        unsafe_allow_html=True,
    )
with col_s3:
    mode_name = {
        "hybrid_rrf_rerank": "RRF + Rerank",
        "hybrid_rrf": "Hybrid RRF",
        "hybrid_weighted": f"Weighted (α={st.session_state.dense_weight:.1f})",
        "hybrid": "Hybrid RRF",
        "dense": "Dense FAISS",
        "bm25": "BM25 Keyword",
        "sparse": "BM25 Keyword",
    }.get(st.session_state.retrieval_mode, "Hybrid RRF")
    st.markdown(
        f"""<div class="stat-card">
            <div class="stat-value" style="font-size:1.15rem;padding-top:6px;">{mode_name}</div>
            <div class="stat-label">Retrieval Mode</div>
        </div>""",
        unsafe_allow_html=True,
    )
with col_s4:
    model_tag = st.session_state.groq_model.split("/")[-1]  # strip provider prefix e.g. qwen/
    model_tag = model_tag[:18] + "…" if len(model_tag) > 18 else model_tag
    st.markdown(
        f"""<div class="stat-card">
            <div class="stat-value" style="font-size:1.15rem;padding-top:6px;color:#a5b4fc;">{model_tag}</div>
            <div class="stat-label">Inference Engine</div>
        </div>""",
        unsafe_allow_html=True,
    )

st.markdown("<div style='height: 12px;'></div>", unsafe_allow_html=True)

# ── Primary Tabs ──────────────────────────────────────────────────────────────
tab_chat, tab_comparison, tab_kb, tab_eval, tab_arch = st.tabs([
    "💬 Clinical Consultation",
    "🔬 Retrieval Comparison & RRF Studio",
    "📑 Knowledge Base & Chunks",
    "📊 Evaluation Dashboard",
    "🏗️ Architecture & Safety",
])


# ══════════════════════════════════════════════════════════════════════════════
#  TAB 1: Clinical Consultation (Chat)
# ══════════════════════════════════════════════════════════════════════════════

with tab_chat:
    # Onboarding callout if not initialized or no docs
    if not st.session_state.pipeline_ready:
        st.info(
            "👋 **Welcome!** To begin, configure your **Groq API Key** in the sidebar and click **Apply / Reconnect Engine**.\n\n"
            "You can obtain a free API key at [console.groq.com](https://console.groq.com)."
        )
    elif st.session_state.chunk_count == 0:
        st.markdown(
            """
            <div style="background:rgba(14,165,233,0.08);border:1px dashed rgba(56,189,248,0.4);border-radius:14px;padding:1.5rem;text-align:center;margin-bottom:1rem;">
                <h3 style="color:#38bdf8;margin:0 0 0.5rem 0;">Knowledge Base is Empty</h3>
                <p style="color:#94a3b8;font-size:0.9rem;max-width:600px;margin:0 auto 1.2rem auto;">
                    Index the curated clinical guidelines (Diabetes, Hypertension, Asthma/COPD) with a single click, or upload your own clinical trial PDFs.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )
        if st.button("🚀 Load Bundled Clinical Knowledge (1-Click)", use_container_width=True):
            with st.spinner("Ingesting guidelines..."):
                ingest_local_data_dir(
                    st.session_state.pipeline,
                    strategy=st.session_state.chunking_strategy,
                    reset_index=True,
                )
            st.rerun()

    # Sample Medical Questions (Click-to-Ask)
    if st.session_state.chunk_count > 0:
        st.markdown("<div style='font-size:0.8rem;color:#94a3b8;font-weight:600;margin-bottom:6px;'>💡 SAMPLE CLINICAL & PATIENT INQUIRIES (CLICK TO ASK):</div>", unsafe_allow_html=True)
        col_q1, col_q2 = st.columns(2)
        with col_q1:
            if st.button("👤 SYN-001: Aarav Mehta glucose, HbA1c & lipids", use_container_width=True):
                st.session_state.pending_prompt = "From patient record SYN-001 (Aarav Mehta), what were his fasting plasma glucose, HbA1c, and lipid profile results, and does the note diagnose diabetes?"
            if st.button("❤️ SYN-002: Nila Raman troponin & cardiology findings", use_container_width=True):
                st.session_state.pending_prompt = "From patient record SYN-002 (Nila Raman), summarize her exertional chest symptoms, troponin results, echocardiogram findings, and current medications."
            if st.button("💉 Metformin renal contraindications & eGFR thresholds", use_container_width=True):
                st.session_state.pending_prompt = "What are the first-line therapy guidelines for Metformin in Type 2 Diabetes, including renal contraindications and eGFR thresholds?"
        with col_q2:
            if st.button("🫁 SYN-003: Dev Iyer diagnosis, organism & antibiotics", use_container_width=True):
                st.session_state.pending_prompt = "From patient record SYN-003 (Dev Iyer), what organism was isolated from sputum culture, what was the discharge diagnosis, and what discharge antibiotics were prescribed?"
            if st.button("🚫 Abstention Test: Dev Iyer smoking & allergy history", use_container_width=True):
                st.session_state.pending_prompt = "According to patient record SYN-003, does Dev Iyer have a documented smoking history or any known drug allergies?"
            if st.button("🫁 Spirometric differentiation: Asthma vs COPD", use_container_width=True):
                st.session_state.pending_prompt = "How are Asthma and COPD differentiated on post-bronchodilator spirometry? Explain FEV1 and FEV1/FVC criteria."

    st.markdown("<div style='height: 8px;'></div>", unsafe_allow_html=True)

    # Render Chat History
    for msg in st.session_state.chat_history:
        if msg["role"] == "user":
            st.markdown(
                f"""
                <div class="chat-bubble-user">
                    <div class="chat-meta-header user">
                        <span>👤 CLINICIAN / RESEARCHER</span>
                    </div>
                    {msg["content"]}
                </div>
                """,
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                f"""
                <div class="chat-bubble-assistant">
                    <div class="chat-meta-header assistant">
                        <span>🏥 CLINICAL ASSISTANT ({msg.get("model", "Groq LLaMA")})</span>
                    </div>
                    {msg["content"]}
                </div>
                """,
                unsafe_allow_html=True,
            )
            # Render Query Intelligence & Trace Debug
            trace = msg.get("trace")
            if trace:
                with st.expander("🔍 Query Intelligence & Trace Debug", expanded=False):
                    t_col1, t_col2, t_col3, t_col4 = st.columns(4)
                    t_col1.metric("Rewrite", f"{trace.get('rewrite_ms', 0):.0f} ms")
                    t_col2.metric("Retrieval", f"{trace.get('retrieval_ms', 0):.0f} ms")
                    t_col3.metric("Rerank", f"{trace.get('rerank_ms', 0):.0f} ms")
                    t_col4.metric("LLM", f"{trace.get('llm_ms', 0):.0f} ms")
                    if trace.get("cache_hit"):
                        st.success(
                            f"⚡ **Semantic Cache Hit** (`{trace.get('cache_type', 'semantic')}`, "
                            f"sim=`{trace.get('cache_similarity', 1.0):.4f}`, "
                            f"corpus=`{trace.get('corpus_fingerprint', '')}`)"
                        )
                    elif trace.get("corpus_fingerprint"):
                        st.caption(f"Cache Miss · Corpus Fingerprint: `{trace.get('corpus_fingerprint')}`")

                    if trace.get("adaptive_rag"):
                        st.markdown(
                            f"**🧭 Day 8 Adaptive Route:** `{trace.get('selected_route', 'unknown')}` "
                            f"(conf=`{trace.get('routing_confidence', 0):.2f}`) · "
                            f"**Retrieval Skipped:** `{trace.get('retrieval_skipped', False)}` · "
                            f"**Strategy:** `{trace.get('retrieval_strategy_used', '')}`"
                        )
                        st.markdown(
                            f"**Evidence Verdict:** initial=`{trace.get('initial_eval_status', 'n/a')}` → "
                            f"final=`{trace.get('final_eval_status', 'n/a')}` · "
                            f"**Corrective Retry Triggered:** `{trace.get('corrective_triggered', False)}` "
                            f"(retries=`{trace.get('retry_count', 0)}`)"
                        )
                        if trace.get("routing_reason"):
                            st.caption(f"Routing reason: {trace.get('routing_reason')}")
                        if trace.get("final_eval_reason"):
                            st.caption(f"Evidence evaluation: {trace.get('final_eval_reason')}")
                        ad_c1, ad_c2, ad_c3 = st.columns(3)
                        ad_c1.metric("Routing", f"{trace.get('routing_ms', 0):.1f} ms")
                        ad_c2.metric("CRAG Eval", f"{trace.get('evaluation_ms', 0):.1f} ms")
                        ad_c3.metric("Corrective Retry", f"{trace.get('corrective_ms', 0):.1f} ms")
                        if trace.get("rewritten_query"):
                            st.markdown(f"**Corrective Rewritten Query:** `{trace.get('rewritten_query')}`")
                    if trace.get("agentic_rag"):
                        st.markdown(
                            f"**🤖 Day 10 Agentic Tool:** `{trace.get('selected_tool', 'n/a')}` · "
                            f"**Decision Source:** `{trace.get('decision_source', 'rule_engine')}` · "
                            f"**Tool Calls:** `{trace.get('tool_call_count', 0)}/{trace.get('max_tool_calls', 2)}` · "
                            f"**Retries:** `{trace.get('retry_count', 0)}/{trace.get('max_retries', 1)}` · "
                            f"**Fallback Triggered:** `{trace.get('fallback_triggered', False)}`"
                        )
                        if trace.get("decision_reason"):
                            st.caption(f"Agent decision: {trace.get('decision_reason')}")
                        ag_c1, ag_c2, ag_c3 = st.columns(3)
                        ag_c1.metric("Decision", f"{trace.get('decision_ms', 0):.1f} ms")
                        ag_c2.metric("Evidence Eval", f"{trace.get('evaluation_ms', 0):.1f} ms")
                        ag_c3.metric("Corrective Retry", f"{trace.get('retry_ms', 0):.1f} ms")
                        if trace.get("tool_calls_made"):
                            st.markdown("**Tool Execution Log:**")
                            for tc_i, tc in enumerate(trace["tool_calls_made"], 1):
                                st.markdown(
                                    f"{tc_i}. `{tc.get('tool_name')}` args=`{tc.get('arguments')}` → "
                                    f"`{tc.get('result_count', 0)}` result(s) in `{tc.get('latency_ms', 0):.1f} ms` (`{tc.get('status')}`)"
                                )
                    if trace.get("multi_agent_rag"):
                        st.markdown(
                            f"**🧩 Day 11–13 LangGraph:** thread=`{trace.get('thread_id', 'default')}` · "
                            f"mode=`{trace.get('execution_mode', 'parallel')}` · "
                            f"branch=`{trace.get('route_branch', 'n/a')}` · "
                            f"task=`{trace.get('task_type', '')}` · "
                            f"authorized_patients=`{trace.get('patient_ids', [])}` · "
                            f"evidence_sufficient=`{trace.get('evidence_sufficient', False)}` · "
                            f"approval=`{trace.get('approval_status', 'not_required')}` · "
                            f"steps=`{trace.get('steps_executed', 0)}/{trace.get('max_steps', 6)}` · "
                            f"llm_calls=`{trace.get('llm_calls', 0)}` · tokens=`{trace.get('tokens_used', 0)}`"
                        )
                        if trace.get("coreference_applied"):
                            st.info(f"🧠 **Follow-Up Resolved:** `{trace.get('resolved_query', '')}` *({trace.get('coreference_reason', '')})*")
                        ma_c1, ma_c2, ma_c3, ma_c4 = st.columns(4)
                        ma_c1.metric("Supervisor", f"{trace.get('supervisor_ms', 0):.1f} ms")
                        ma_c2.metric("Retrieval / Fan-Out", f"{trace.get('retrieval_ms', 0):.1f} ms")
                        ma_c3.metric("Analysis / Direct", f"{trace.get('analysis_ms', 0):.1f} ms")
                        ma_c4.metric("Response / Gate", f"{trace.get('response_ms', 0):.1f} ms")
                        b_lat = trace.get("branch_latencies_ms") or {}
                        if b_lat:
                            st.markdown(
                                f"**⚡ Parallel Fan-Out Latencies (wall=`{trace.get('parallel_wall_ms', 0):.1f} ms`):** "
                                f"Dense=`{b_lat.get('dense', 0):.1f} ms` · "
                                f"BM25=`{b_lat.get('bm25', 0):.1f} ms` · "
                                f"Graph=`{b_lat.get('graph', 0):.1f} ms` · "
                                f"Aggregate/Rerank=`{b_lat.get('aggregate_rerank', 0):.1f} ms` · "
                                f"Validation=`{b_lat.get('evidence_validation', 0):.1f} ms`"
                            )
                        if trace.get("node_errors"):
                            st.warning(f"🛡️ **Node Error Isolation Recovered:** `{trace['node_errors']}`")
                        # ── Day 14: Coordination & Conflicts ────────────────────────────────
                        st.markdown(
                            f"**🤝 Day 14 Coordination & Contracts:** "
                            f"status=`{trace.get('coordination_status', 'complete')}` · "
                            f"confidence=`{trace.get('effective_confidence', 1.0):.2f}` · "
                            f"envelopes=`{len(trace.get('agent_messages') or [])}` · "
                            f"conflicts=`{len(trace.get('conflicts_detected') or [])}` · "
                            f"contract_violations=`{len(trace.get('contract_violations') or [])}`"
                        )
                        if trace.get("conflicts_detected"):
                            st.error("⚠️ **Detected Clinical Source Conflicts:**")
                            for c_item in trace["conflicts_detected"]:
                                st.markdown(f"- **{c_item.get('conflict_id')}**: {c_item.get('summary')}")
                        if trace.get("contract_violations"):
                            st.error(f"🚫 **Schema / ACL Contract Violations:** `{trace['contract_violations']}`")
                        if trace.get("agent_messages"):
                            st.markdown("**Validated Agent Message Envelopes (`AgentMessageEnvelope`):**")
                            for env in trace["agent_messages"]:
                                st.markdown(
                                    f"- `{env.get('agent_name')}` (`{env.get('task_id')}`) · "
                                    f"status=`{env.get('status')}` · conf=`{env.get('confidence', 0.0):.2f}` · "
                                    f"evidence=`{len(env.get('evidence') or [])}` · "
                                    f"errors=`{len(env.get('errors') or [])}`"
                                )
                        # ── Day 16: Structured Output Schema & Repair Telemetry ───────────
                        s_out = trace.get("structured_output")
                        if isinstance(s_out, dict):
                            st.markdown(
                                f"**🧾 Day 16 Structured Output (`StructuredMedicalResponse`):** "
                                f"status=`{s_out.get('status')}` · "
                                f"parse_mode=`{s_out.get('parse_mode')}` · "
                                f"repair_attempts=`{s_out.get('repair_attempts', 0)}` · "
                                f"confidence=`{s_out.get('confidence', 0.0):.2f}` · "
                                f"findings=`{len(s_out.get('findings') or [])}` · "
                                f"citations=`{len(s_out.get('citations') or [])}` · "
                                f"missing_evidence=`{len(s_out.get('missing_evidence') or [])}`"
                            )
                            if trace.get("output_validation_errors"):
                                st.caption(f"Repair / validation audit events: {len(trace['output_validation_errors'])}")
                            st.json(s_out, expanded=False)
                        if trace.get("agent_trace"):
                            st.markdown("**LangGraph Execution Trace (`Route -> Subgraph/Retrieve -> Analyze/Abstain -> Respond`):**")
                            for at in trace["agent_trace"]:
                                st.markdown(
                                    f"{at.get('step', '?')}. **{at.get('agent_name')}** (`{at.get('status')}`) — "
                                    f"{at.get('latency_ms', 0):.1f} ms · llm_calls=`{at.get('llm_calls', 0)}` · "
                                    f"tokens=`{at.get('tokens_used', 0)}` — *{at.get('output_summary', '')}*"
                                )
                    if trace.get("use_graph_rag"):
                        st.markdown(
                            f"**🕸️ Day 9 GraphRAG:** triggered=`{trace.get('graph_triggered', False)}` · "
                            f"backend=`{trace.get('graph_backend', 'n/a')}` · "
                            f"cypher_queries=`{trace.get('graph_cypher_count', 0)}` · "
                            f"graph_ms=`{trace.get('graph_ms', 0):.1f} ms`"
                        )
                        if trace.get("graph_facts"):
                            st.markdown("**Knowledge Graph Triples / Verified Facts:**")
                            for gf in trace["graph_facts"][:8]:
                                st.markdown(f"- `{gf}`")
                    # ── Day 19: LLMOps & Trace Timings ──────────────────────────────
                    if trace.get("trace_id") or trace.get("span_timings_ms") or trace.get("token_usage"):
                        st.markdown(
                            f"**📈 LLMOps & Trace Timings (Day 19):** "
                            f"trace_id=`{trace.get('trace_id', 'n/a')}` · "
                            f"prompt_version=`{trace.get('prompt_version', 'n/a')}` · "
                            f"est_cost=`${float(trace.get('estimated_cost_usd', 0.0) or 0.0):.6f}`"
                        )
                        span_ms = trace.get("span_timings_ms") or {}
                        tok = trace.get("token_usage") or {}
                        if span_ms:
                            span_parts = [f"{k}=`{float(v):.1f}ms`" for k, v in span_ms.items()]
                            st.markdown("Spans: " + " · ".join(span_parts))
                        st.caption(
                            f"Tokens: in={int(tok.get('input_tokens', 0) or 0)}, "
                            f"out={int(tok.get('output_tokens', 0) or 0)}, "
                            f"total={int(tok.get('total_tokens', 0) or 0)}"
                        )
                        if st.session_state.get("pipeline_ready") and getattr(st.session_state.pipeline, "metrics", None) is not None:
                            obs_sum = st.session_state.pipeline.metrics.summarize()
                            lat_sum = obs_sum.get("latency_ms", {})
                            st.caption(
                                f"Rolling Summary ({obs_sum.get('total_requests', 0)} reqs): "
                                f"P50={lat_sum.get('p50', 0):.1f}ms · "
                                f"P95={lat_sum.get('p95', 0):.1f}ms · "
                                f"P99={lat_sum.get('p99', 0):.1f}ms · "
                                f"err_rate={obs_sum.get('error_rate_pct', 0):.1f}%"
                            )
                    st.markdown(f"**Chunking Strategy:** `{trace.get('chunking_strategy', 'fixed')}`" + (f" *(mapped {trace.get('child_hits', 0)} child chunks → {trace.get('num_chunks', 0)} parent chunks)*" if trace.get("parent_mapped") else ""))
                    thresh_val = trace.get("min_relevance_threshold")
                    thresh_label = f"`{thresh_val:.2f}` ({trace.get('score_scale', 'unscored')})" if thresh_val is not None else "`Disabled`"
                    st.markdown(
                        f"**Retrieval Mode:** `{trace.get('mode', 'hybrid_rrf')}` · "
                        f"**Threshold:** {thresh_label} · "
                        f"**Filtered Out:** `{trace.get('chunks_filtered_count', 0)}` / `{trace.get('chunks_before_filter', 0)}`"
                    )
                    if trace.get("retrieval_config"):
                        st.json(trace["retrieval_config"], expanded=False)
                    st.markdown(f"**Original Query:** `{trace.get('original_query', '')}`")
                    if trace.get("use_rewriter"):
                        st.markdown(f"**Rewritten Query:** `{trace.get('rewritten_query', '')}`")
                    if trace.get("sub_queries"):
                        st.markdown("**Generated Sub-Queries (Multi-Query RRF):**")
                        for sq_i, sq in enumerate(trace["sub_queries"], 1):
                            st.markdown(f"{sq_i}. `{sq}`")
                    if trace.get("hypothetical_passage"):
                        st.markdown("**HyDE Hypothetical Passage** *(vector search only — excluded from answer prompt)*:")
                        st.info(trace["hypothetical_passage"])

            # Render Source Provenance
            sources = msg.get("sources", [])
            if sources:
                with st.expander(f"📑 Verified Citations ({len(sources)} Evidence Chunks Retrieved)", expanded=False):
                    for idx, src in enumerate(sources, 1):
                        fname = os.path.basename(src.get("source", "unknown"))
                        strategy_tag = src.get("chunking_strategy")
                        doc_id = src.get("document_id")
                        section = src.get("section")
                        parent_id = src.get("parent_id")
                        context_header = src.get("context_header")
                        boundary_reason = src.get("semantic_boundary_reason")
                        rel_score = src.get("relevance_score")
                        weighted_score = src.get("weighted_score")
                        rrf_score = src.get("rrf_score")
                        rerank_score = src.get("rerank_score")
                        dense_rank = src.get("dense_rank")
                        bm25_rank = src.get("bm25_rank")

                        badges_html = ""
                        if strategy_tag:
                            badges_html += f'<span class="badge badge-indigo">{strategy_tag}</span> '
                        if doc_id:
                            badges_html += f'<span class="badge badge-cyan">{doc_id}</span> '
                        if rel_score is not None:
                            badges_html += f'<span class="badge badge-emerald">Rel: {rel_score:.3f}</span> '
                        if rerank_score is not None:
                            badges_html += f'<span class="badge badge-amber">Rerank: {rerank_score:.3f}</span> '
                        if weighted_score is not None:
                            badges_html += f'<span class="badge badge-emerald">Weighted: {weighted_score:.3f}</span> '
                        if rrf_score is not None:
                            badges_html += f'<span class="badge badge-emerald">RRF: {rrf_score}</span> '
                        if dense_rank is not None:
                            badges_html += f'<span class="badge badge-cyan">Dense #{dense_rank}</span> '
                        if bm25_rank is not None:
                            badges_html += f'<span class="badge badge-indigo">BM25 #{bm25_rank}</span> '

                        extra_meta = []
                        if section:
                            extra_meta.append(f"Section: {section}")
                        if parent_id and src.get("matched_child_ids"):
                            extra_meta.append(f"Parent: {parent_id} ({len(src['matched_child_ids'])} child hit(s))")
                        if context_header:
                            extra_meta.append(f"Indexed Context Header: {context_header}")
                        if boundary_reason:
                            extra_meta.append(f"Boundary: {boundary_reason}")
                        meta_line = (
                            f'<div style="font-size:0.75rem;color:#64748b;margin-bottom:6px;">{" · ".join(extra_meta)}</div>'
                            if extra_meta
                            else ""
                        )
                        display_text = src.get("original_text") or src.get("text", "")

                        st.markdown(
                            f"""
                            <div class="source-box">
                                <div class="source-box-header">
                                    <span class="source-title">Evidence Chunk #{idx} · {fname}</span>
                                    <div>{badges_html}</div>
                                </div>
                                {meta_line}
                                <div class="source-text">{display_text}</div>
                            </div>
                            """,
                            unsafe_allow_html=True,
                        )

    # Render pending Human-in-the-Loop Clinical Review gate (Day 12)
    pending_hitl = st.session_state.get("pending_hitl_review")
    if pending_hitl and st.session_state.get("pipeline_ready"):
        with st.container(border=True):
            st.warning(f"🩺 **Human-in-the-Loop Review Pending** — Thread `{pending_hitl.get('thread_id')}`")
            st.markdown(f"**Proposed Clinical Summary:**\n\n{pending_hitl.get('proposed_summary', '')}")
            st.caption(pending_hitl.get("disclaimer", "Informational AI draft — requires human clinical review before export"))
            rev_notes = st.text_input("Clinician Review Notes (optional)", key="hitl_review_notes")
            h_col1, h_col2 = st.columns(2)
            if h_col1.button("✅ Approve & Unlock Export", use_container_width=True, type="primary"):
                if st.session_state.get("remote_mode"):
                    r_out = RemoteRAGClient().resume_review(
                        thread_id=pending_hitl["thread_id"],
                        decision="approved",
                        reviewer="Clinician",
                        notes=rev_notes,
                    )
                else:
                    r_out = st.session_state.pipeline.resume_review(
                        thread_id=pending_hitl["thread_id"],
                        decision="approved",
                        reviewer="Clinician",
                        notes=rev_notes,
                    )
                st.session_state.pending_hitl_review = None
                st.session_state.chat_history.append({
                    "role": "assistant",
                    "content": f"✅ **Clinician Approved Export:**\n\n{r_out.get('reviewed_summary', '')}",
                    "sources": pending_hitl.get("sources", []),
                    "model": "HITL Approved",
                })
                st.rerun()
            if h_col2.button("❌ Reject Draft", use_container_width=True):
                if st.session_state.get("remote_mode"):
                    r_out = RemoteRAGClient().resume_review(
                        thread_id=pending_hitl["thread_id"],
                        decision="rejected",
                        reviewer="Clinician",
                        notes=rev_notes,
                    )
                else:
                    r_out = st.session_state.pipeline.resume_review(
                        thread_id=pending_hitl["thread_id"],
                        decision="rejected",
                        reviewer="Clinician",
                        notes=rev_notes,
                    )
                st.session_state.pending_hitl_review = None
                st.session_state.chat_history.append({
                    "role": "assistant",
                    "content": f"❌ {r_out.get('final_answer', 'Export blocked during human review.')}",
                    "sources": [],
                    "model": "HITL Rejected",
                })
                st.rerun()

    # Handle Pending Prompt or Chat Input
    query_to_execute = None
    if st.session_state.pending_prompt:
        query_to_execute = st.session_state.pending_prompt
        st.session_state.pending_prompt = None

    chat_input = st.chat_input("Ask a clinical guideline, pharmacology, or diagnostic inquiry...")
    if chat_input and chat_input.strip():
        query_to_execute = chat_input.strip()

    if query_to_execute:
        if not st.session_state.pipeline_ready:
            st.error("Please configure the pipeline with a Groq API key first.")
        elif st.session_state.chunk_count == 0:
            st.warning("Please index documents into the knowledge base first.")
        else:
            # 1. Append User Message
            st.session_state.chat_history.append({
                "role": "user",
                "content": query_to_execute,
                "sources": [],
            })

            if st.session_state.get("remote_mode"):
                require_hitl = bool(st.session_state.get("require_human_review", False))
                use_multi_agent = bool(st.session_state.get("use_multi_agent_rag", False)) or require_hitl
                use_parallel = bool(st.session_state.get("use_parallel_graph", True))
                active_thread_id = (st.session_state.get("thread_id") or "medical_session_001").strip()
                raw_auth = (st.session_state.get("authorized_patients_input") or "").strip()
                auth_patient_list = [p.strip().upper() for p in raw_auth.split(",") if p.strip()] if raw_auth else None
                try:
                    api_res = RemoteRAGClient().query(
                        query=query_to_execute,
                        mode=st.session_state.retrieval_mode,
                        top_k=st.session_state.top_k,
                        use_rewriter=bool(st.session_state.get("use_rewriter", False)),
                        use_multi_query=bool(st.session_state.get("use_multi_query", False)),
                        use_reranker=bool(st.session_state.get("use_reranker", True)),
                        use_hyde=bool(st.session_state.get("use_hyde", False)),
                        use_cache=bool(st.session_state.get("use_semantic_cache", True)),
                        multi_agent_rag=use_multi_agent,
                        parallel_graph=use_parallel,
                        thread_id=active_thread_id,
                        authorized_patient_ids=auth_patient_list,
                        require_human_review=require_hitl,
                    )
                    sources = api_res.get("citations") or []
                    trace = {
                        "original_query": query_to_execute,
                        "mode": st.session_state.retrieval_mode,
                        "chunking_strategy": st.session_state.chunking_strategy,
                        "trace_id": api_res.get("trace_id"),
                        "prompt_version": api_res.get("prompt_version"),
                        "span_timings_ms": api_res.get("span_timings_ms", {}),
                        "token_usage": api_res.get("token_usage", {}),
                        "estimated_cost_usd": api_res.get("estimated_cost_usd", 0.0),
                        "structured_output": api_res.get("structured_output"),
                        "agent_messages": api_res.get("agent_messages", []),
                        "conflicts_detected": api_res.get("conflicts_detected", []),
                        "coordination_status": api_res.get("coordination_status"),
                        "cache_hit": api_res.get("cache_hit", False),
                        "corpus_fingerprint": api_res.get("corpus_fingerprint", ""),
                    }
                    if api_res.get("pending_review"):
                        st.session_state.pending_hitl_review = {
                            "thread_id": active_thread_id,
                            "proposed_summary": api_res.get("answer", ""),
                            "disclaimer": (api_res.get("interrupt_payload") or {}).get(
                                "disclaimer",
                                "Informational AI draft — requires human clinical review before export",
                            ),
                            "sources": sources,
                        }
                    st.session_state.last_sources = sources
                    st.session_state.chat_history.append({
                        "role": "assistant",
                        "content": api_res.get("answer", ""),
                        "sources": sources,
                        "trace": trace,
                        "model": f"FastAPI Remote ({st.session_state.get('remote_api_url')})",
                    })
                    st.rerun()
                except Exception as exc:
                    st.error(f"Remote backend request failed: {exc}")
                    st.stop()

            pipeline = st.session_state.pipeline
            pipeline.top_k = st.session_state.top_k
            mode = st.session_state.retrieval_mode
            t_req0 = time.perf_counter()
            use_adaptive = bool(st.session_state.get("use_adaptive_rag", False))
            use_graph = bool(st.session_state.get("use_graph_rag", False))
            use_agentic = bool(st.session_state.get("use_agentic_rag", False))
            agent_mode = st.session_state.get("agentic_mode", "rule")
            require_hitl = bool(st.session_state.get("require_human_review", False))
            use_multi_agent = bool(st.session_state.get("use_multi_agent_rag", False)) or require_hitl
            use_parallel = bool(st.session_state.get("use_parallel_graph", True))
            active_thread_id = (st.session_state.get("thread_id") or "medical_session_001").strip()
            raw_auth = (st.session_state.get("authorized_patients_input") or "").strip()
            auth_patient_list = [p.strip().upper() for p in raw_auth.split(",") if p.strip()] if raw_auth else None
            fp_tags = []
            if use_multi_agent:
                fp_tags.append(f"multi_agent:{'parallel' if use_parallel else 'sequential'}:{active_thread_id}")
            if use_agentic:
                fp_tags.append(f"agentic:{agent_mode}")
            if use_adaptive:
                fp_tags.append("adaptive")
            if use_graph:
                fp_tags.append("graph")
            fp_strategy = (
                f"{st.session_state.chunking_strategy}:{':'.join(fp_tags)}"
                if fp_tags
                else st.session_state.chunking_strategy
            )
            corpus_fp = pipeline.get_corpus_fingerprint(
                chunking_strategy=fp_strategy,
                config=pipeline.retrieval_config,
            )

            # 1b. Check Document- & Entity-Aware Semantic Cache (bypass during HITL or active multi-turn thread)
            mem_turns = (
                len(pipeline.multi_agent.memory.get_thread_history(active_thread_id))
                if getattr(pipeline, "multi_agent", None)
                else 0
            )
            bypass_ui_cache = require_hitl or (use_multi_agent and mem_turns > 0)
            if not bypass_ui_cache and st.session_state.get("use_semantic_cache", True) and getattr(pipeline, "cache", None) is not None:
                cached = pipeline.cache.get(query_to_execute, corpus_fingerprint=corpus_fp)
                if cached is not None:
                    total_ms = round((time.perf_counter() - t_req0) * 1000.0, 2)
                    c_trace = dict(cached.get("trace") or {})
                    c_trace.update({
                        "original_query": query_to_execute,
                        "mode": mode,
                        "chunking_strategy": st.session_state.chunking_strategy,
                        "cache_hit": True,
                        "cache_type": cached.get("cache_type", "semantic"),
                        "cache_similarity": cached.get("cache_similarity", 1.0),
                        "corpus_fingerprint": corpus_fp,
                        "rewrite_ms": 0.0,
                        "retrieval_ms": 0.0,
                        "rerank_ms": 0.0,
                        "llm_ms": 0.0,
                        "total_ms": total_ms,
                    })
                    if getattr(pipeline, "logger", None) is not None:
                        pipeline.logger.log_query_event(
                            query=query_to_execute,
                            mode=mode,
                            chunking_strategy=st.session_state.chunking_strategy,
                            retrieval_ms=0.0,
                            rerank_ms=0.0,
                            llm_ms=0.0,
                            total_ms=total_ms,
                            cache_hit=True,
                            cache_type=cached.get("cache_type", "semantic"),
                            chunks_returned=len(cached.get("sources") or []),
                            chunks_filtered=0,
                            status="ok",
                        )
                    if hasattr(pipeline, "_record_day19_trace"):
                        obs = pipeline._record_day19_trace(
                            query=query_to_execute,
                            trace=c_trace,
                            total_ms=total_ms,
                            status="ok",
                            structured_output=c_trace.get("structured_output") if isinstance(c_trace.get("structured_output"), dict) else None,
                            patient_ids=c_trace.get("patient_ids"),
                            thread_id=active_thread_id,
                            cache_hit=True,
                            docs_count=len(cached.get("sources") or []),
                        )
                        c_trace.update(obs)
                    st.session_state.last_sources = cached.get("sources") or []
                    st.session_state.chat_history.append({
                        "role": "assistant",
                        "content": cached["answer"],
                        "sources": cached.get("sources") or [],
                        "trace": c_trace,
                        "model": f"{st.session_state.groq_model} (Cached)",
                    })
                    st.rerun()

            # 2. Retrieve Evidence (Day 8 Adaptive/Corrective RAG OR Day 5+Phase 3 Pipeline)
            trace = {}
            prompt_override = None
            adaptive_abstain_msg = None
            with st.spinner("🔍 Executing configured retrieval pipeline..."):
                try:
                    if use_multi_agent:
                        pipeline.chunking_strategy = st.session_state.chunking_strategy
                        ma_res = pipeline.multi_agent.run(
                            query_to_execute,
                            thread_id=active_thread_id,
                            authorized_patient_ids=auth_patient_list,
                            require_human_review=require_hitl,
                            execution_mode="parallel" if use_parallel else "sequential",
                        )
                        retrieved_chunks = ma_res["sources"]
                        trace = ma_res["trace"]
                        trace["cache_hit"] = False
                        trace["corpus_fingerprint"] = corpus_fp
                        total_ms = round((time.perf_counter() - t_req0) * 1000.0, 2)
                        trace["total_ms"] = total_ms
                        if ma_res.get("pending_review"):
                            st.session_state.pending_hitl_review = {
                                "thread_id": active_thread_id,
                                "proposed_summary": ma_res.get("proposed_summary", ma_res["answer"]),
                                "disclaimer": (ma_res.get("interrupt_payload") or {}).get(
                                    "disclaimer",
                                    "Informational AI draft — requires human clinical review before export",
                                ),
                                "sources": retrieved_chunks,
                            }
                        if (
                            not bypass_ui_cache
                            and not ma_res.get("pending_review")
                            and st.session_state.get("use_semantic_cache", True)
                            and getattr(pipeline, "cache", None) is not None
                            and not ma_res["errors"]
                        ):
                            pipeline.cache.set(
                                query=query_to_execute,
                                answer=ma_res["answer"],
                                sources=retrieved_chunks,
                                trace=trace,
                                corpus_fingerprint=corpus_fp,
                            )
                        if getattr(pipeline, "logger", None) is not None:
                            pipeline.logger.log_query_event(
                                query=query_to_execute,
                                mode=trace.get("mode", "langgraph"),
                                chunking_strategy=st.session_state.chunking_strategy,
                                retrieval_ms=float(trace.get("retrieval_ms", 0.0)),
                                rerank_ms=0.0,
                                llm_ms=float(trace.get("llm_ms", 0.0)),
                                total_ms=total_ms,
                                cache_hit=False,
                                chunks_returned=len(retrieved_chunks),
                                chunks_filtered=0,
                                status="abstain" if not ma_res["evidence_sufficient"] else "ok",
                            )
                        if hasattr(pipeline, "_record_day19_trace"):
                            s_out_ma = ma_res.get("structured_output") or trace.get("structured_output")
                            obs = pipeline._record_day19_trace(
                                query=query_to_execute,
                                trace=trace,
                                total_ms=total_ms,
                                status=(
                                    "hitl_paused"
                                    if ma_res.get("pending_review")
                                    else ("abstain" if not ma_res["evidence_sufficient"] else "ok")
                                ),
                                structured_output=s_out_ma if isinstance(s_out_ma, dict) else None,
                                patient_ids=ma_res.get("patient_ids"),
                                thread_id=active_thread_id,
                                cache_hit=False,
                                docs_count=len(retrieved_chunks),
                                conflicts_count=len(ma_res.get("conflicts_detected", [])),
                                hitl_paused=bool(ma_res.get("pending_review")),
                            )
                            trace.update(obs)
                        st.session_state.last_sources = retrieved_chunks
                        st.session_state.chat_history.append({
                            "role": "assistant",
                            "content": ma_res["answer"],
                            "sources": retrieved_chunks,
                            "trace": trace,
                            "model": (
                                f"{st.session_state.groq_model} (LangGraph Multi-Agent)"
                                if ma_res["evidence_sufficient"]
                                else "LangGraph Abstention Guardrail"
                            ),
                        })
                        st.rerun()
                    elif use_agentic:
                        pipeline.chunking_strategy = st.session_state.chunking_strategy
                        plan = pipeline.agent.plan_and_retrieve(
                            query_to_execute,
                            agent_mode=agent_mode,
                        )
                        retrieved_chunks = plan["sources"]
                        trace = plan["trace"]
                        trace["cache_hit"] = False
                        trace["corpus_fingerprint"] = corpus_fp
                        if plan["should_abstain"]:
                            adaptive_abstain_msg = plan["abstention_message"]
                        else:
                            prompt_override = plan["prompt"]
                        st.session_state.last_sources = retrieved_chunks
                    elif use_adaptive:
                        pipeline.chunking_strategy = st.session_state.chunking_strategy
                        plan = pipeline.adaptive_retriever.plan_and_retrieve(
                            query_to_execute,
                            top_k=st.session_state.top_k,
                            config=pipeline.retrieval_config,
                            use_graph_rag=use_graph,
                        )
                        retrieved_chunks = plan["sources"]
                        trace = plan["trace"]
                        trace["cache_hit"] = False
                        trace["corpus_fingerprint"] = corpus_fp
                        if plan["should_abstain"]:
                            adaptive_abstain_msg = plan["abstention_message"]
                        else:
                            prompt_override = plan["prompt"]
                        st.session_state.last_sources = retrieved_chunks
                    else:
                        use_rr_flag = (
                            True
                            if mode == "hybrid_rrf_rerank"
                            else (st.session_state.use_reranker if mode == "hybrid_rrf" else False)
                        )
                        retrieved_chunks, trace = pipeline.retrieve_with_trace(
                            query_to_execute,
                            mode=mode,
                            use_rewriter=st.session_state.use_rewriter,
                            use_multi_query=st.session_state.use_multi_query,
                            use_reranker=use_rr_flag,
                            use_hyde=st.session_state.use_hyde,
                            chunking_strategy=st.session_state.chunking_strategy,
                            config=pipeline.retrieval_config,
                            use_graph_rag=use_graph,
                        )
                        trace["cache_hit"] = False
                        trace["corpus_fingerprint"] = corpus_fp
                        st.session_state.last_sources = retrieved_chunks
                except Exception as e:
                    st.error(f"Retrieval failure: {e}")
                    retrieved_chunks = []

            # 3. Safe Abstention Short-Circuit (Day 8 CRAG Abstention OR Day 5 Threshold Abstention)
            if adaptive_abstain_msg is not None:
                trace["llm_ms"] = 0.0
                total_ms = round((time.perf_counter() - t_req0) * 1000.0, 2)
                trace["total_ms"] = total_ms
                if getattr(pipeline, "logger", None) is not None:
                    pipeline.logger.log_query_event(
                        query=query_to_execute,
                        mode=trace.get("mode", "adaptive"),
                        chunking_strategy=st.session_state.chunking_strategy,
                        retrieval_ms=float(trace.get("retrieval_ms", 0.0)),
                        rerank_ms=float(trace.get("rerank_ms", 0.0)),
                        llm_ms=0.0,
                        total_ms=total_ms,
                        cache_hit=False,
                        chunks_returned=len(retrieved_chunks),
                        chunks_filtered=int(trace.get("chunks_filtered_count", 0)),
                        status="abstain_crag",
                    )
                st.session_state.chat_history.append({
                    "role": "assistant",
                    "content": (
                        f"{adaptive_abstain_msg}\n\n"
                        f"*(Adaptive Route: `{trace.get('selected_route')}` · "
                        f"Verdict: `{trace.get('initial_eval_status')}` → `{trace.get('final_eval_status')}` · "
                        f"Corrective Retry: `{trace.get('corrective_triggered')}`)*"
                    ),
                    "sources": retrieved_chunks,
                    "trace": trace,
                    "model": "CRAG Abstention Guardrail",
                })
                st.rerun()

            if not retrieved_chunks and not trace.get("retrieval_skipped"):
                from rag.pipeline import NO_RELEVANT_CHUNKS_ABSTENTION
                trace["llm_ms"] = 0.0
                total_ms = round((time.perf_counter() - t_req0) * 1000.0, 2)
                if getattr(pipeline, "logger", None) is not None:
                    pipeline.logger.log_query_event(
                        query=query_to_execute,
                        mode=mode,
                        chunking_strategy=st.session_state.chunking_strategy,
                        retrieval_ms=float(trace.get("retrieval_ms", 0.0)),
                        rerank_ms=float(trace.get("rerank_ms", 0.0)),
                        llm_ms=0.0,
                        total_ms=total_ms,
                        cache_hit=False,
                        chunks_returned=0,
                        chunks_filtered=int(trace.get("chunks_filtered_count", 0)),
                        status="abstain_threshold",
                    )
                st.session_state.chat_history.append({
                    "role": "assistant",
                    "content": (
                        f"{NO_RELEVANT_CHUNKS_ABSTENTION}\n\n"
                        f"*(Filtered {trace.get('chunks_filtered_count', 0)} chunk(s) below relevance threshold "
                        f"`{trace.get('min_relevance_threshold')}` on `{trace.get('score_scale')}` scale.)*"
                    ),
                    "sources": [],
                    "trace": trace,
                    "model": "Threshold Guardrail",
                })
                st.rerun()

            # 4. Format Prompt (ONLY real retrieved chunks, never HyDE passage; or General route prompt)
            from rag.prompt import build_prompt
            prompt = prompt_override if prompt_override is not None else build_prompt(query_to_execute, retrieved_chunks)

            # 5. Stream Assistant Generation
            placeholder = st.empty()
            full_response = ""

            if pipeline.llm:
                t_llm0 = time.perf_counter()
                try:
                    for delta in pipeline.llm.stream(prompt):
                        full_response += delta
                        placeholder.markdown(
                            f"""
                            <div class="chat-bubble-assistant">
                                <div class="chat-meta-header assistant">
                                    <span>🏥 CLINICAL ASSISTANT (Streaming...)</span>
                                </div>
                                {full_response}▌
                            </div>
                            """,
                            unsafe_allow_html=True,
                        )
                    trace["llm_ms"] = round((time.perf_counter() - t_llm0) * 1000.0, 2)
                    total_ms = round((time.perf_counter() - t_req0) * 1000.0, 2)
                    trace["total_ms"] = total_ms
                    if st.session_state.get("use_semantic_cache", True) and getattr(pipeline, "cache", None) is not None:
                        pipeline.cache.set(
                            query_to_execute,
                            answer=full_response,
                            sources=retrieved_chunks,
                            trace=trace,
                            corpus_fingerprint=corpus_fp,
                        )
                    if getattr(pipeline, "logger", None) is not None:
                        pipeline.logger.log_query_event(
                            query=query_to_execute,
                            mode=mode,
                            chunking_strategy=st.session_state.chunking_strategy,
                            retrieval_ms=float(trace.get("retrieval_ms", 0.0)),
                            rerank_ms=float(trace.get("rerank_ms", 0.0)),
                            llm_ms=float(trace.get("llm_ms", 0.0)),
                            total_ms=total_ms,
                            cache_hit=False,
                            chunks_returned=len(retrieved_chunks),
                            chunks_filtered=int(trace.get("chunks_filtered_count", 0)),
                            status="ok",
                        )
                    if hasattr(pipeline, "_record_day19_trace"):
                        obs = pipeline._record_day19_trace(
                            query=query_to_execute,
                            trace=trace,
                            total_ms=total_ms,
                            status="ok",
                            thread_id=active_thread_id,
                            cache_hit=False,
                            docs_count=len(retrieved_chunks),
                        )
                        trace.update(obs)
                    placeholder.empty()
                    st.session_state.chat_history.append({
                        "role": "assistant",
                        "content": full_response,
                        "sources": retrieved_chunks,
                        "trace": trace,
                        "model": st.session_state.groq_model,
                    })
                except Exception as e:
                    trace["llm_ms"] = round((time.perf_counter() - t_llm0) * 1000.0, 2)
                    total_ms = round((time.perf_counter() - t_req0) * 1000.0, 2)
                    if getattr(pipeline, "logger", None) is not None:
                        pipeline.logger.log_query_event(
                            query=query_to_execute,
                            mode=mode,
                            chunking_strategy=st.session_state.chunking_strategy,
                            retrieval_ms=float(trace.get("retrieval_ms", 0.0)),
                            rerank_ms=float(trace.get("rerank_ms", 0.0)),
                            llm_ms=float(trace.get("llm_ms", 0.0)),
                            total_ms=total_ms,
                            cache_hit=False,
                            chunks_returned=len(retrieved_chunks),
                            chunks_filtered=int(trace.get("chunks_filtered_count", 0)),
                            status="error",
                            error_type=type(e).__name__,
                        )
                    error_text = f"⚠️ Inference failure: {str(e)}"
                    placeholder.empty()
                    st.session_state.chat_history.append({
                        "role": "assistant",
                        "content": error_text,
                        "sources": retrieved_chunks,
                        "trace": trace,
                        "model": st.session_state.groq_model,
                    })
            else:
                placeholder.empty()
                st.session_state.chat_history.append({
                    "role": "assistant",
                    "content": f"[Groq LLM is not connected. API Key required to stream generation.]\n\n**Generated Context Prompt:**\n\n```\n{prompt}\n```",
                    "sources": retrieved_chunks,
                    "trace": trace,
                    "model": "Prompt Preview",
                })

            st.rerun()

    # Export Chat Option
    if st.session_state.chat_history:
        st.markdown("<div style='height: 16px;'></div>", unsafe_allow_html=True)
        export_text = "# Medical Hybrid RAG – Clinical Consultation Log\n\n"
        for m in st.session_state.chat_history:
            role_label = "Clinician" if m["role"] == "user" else "Medical Assistant"
            export_text += f"### {role_label}\n{m['content']}\n\n"
            if m.get("sources"):
                export_text += "**Citations:**\n"
                for s in m["sources"]:
                    export_text += f"- [{s.get('source', 'Unknown')}]: {s.get('text', '')[:120]}...\n"
                export_text += "\n"

        st.download_button(
            label="📥 Export Consultation (Markdown)",
            data=export_text,
            file_name="clinical_consultation_log.md",
            mime="text/markdown",
            use_container_width=False,
        )


# ══════════════════════════════════════════════════════════════════════════════
#  TAB 2: Retrieval Comparison & RRF Studio
# ══════════════════════════════════════════════════════════════════════════════

with tab_comparison:
    st.markdown("### 🔬 Side-by-Side Retrieval Studio")
    st.caption(
        "Demonstrate the power of Hybrid RAG: inspect how Dense Semantic Search (FAISS), "
        "Sparse Lexical Search (BM25), and Reciprocal Rank Fusion (RRF) rank the same query."
    )

    with st.form("comparison_form"):
        comp_query = st.text_input(
            "Test Clinical Query:",
            value="eGFR renal cutoff for Metformin lactic acidosis",
            placeholder="e.g. eGFR renal cutoff for Metformin lactic acidosis",
        )
        comp_k = st.slider("Results to Compare", 1, 10, 3)
        comp_submitted = st.form_submit_button("🔎 Run Comparison Benchmark", use_container_width=True)

    if comp_submitted and comp_query:
        if not st.session_state.pipeline_ready or st.session_state.chunk_count == 0:
            st.warning("Please index documents into the knowledge base first.")
        else:
            pipeline = st.session_state.pipeline
            with st.spinner("Executing Dense, Sparse, and RRF queries..."):
                dense_hits = pipeline.retrieve(comp_query, top_k=comp_k, mode="dense")
                sparse_hits = pipeline.retrieve(comp_query, top_k=comp_k, mode="sparse")
                hybrid_hits = pipeline.retrieve(comp_query, top_k=comp_k, mode="hybrid")

            col_d, col_s, col_h = st.columns(3)

            with col_d:
                st.markdown("#### 🧠 Dense FAISS (Semantic)")
                st.caption("Captures clinical context & synonyms")
                if not dense_hits:
                    st.info("No dense results.")
                for i, hit in enumerate(dense_hits, 1):
                    src_f = os.path.basename(hit.get("source", "unknown"))
                    st.markdown(
                        f"""
                        <div class="source-box" style="border-left: 3px solid #38bdf8;">
                            <div style="font-weight:700;color:#38bdf8;margin-bottom:4px;">Rank #{i} · {src_f}</div>
                            <div class="source-text">{hit.get("text", "")[:320]}...</div>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )

            with col_s:
                st.markdown("#### 🔤 Sparse BM25 (Lexical)")
                st.caption("Guarantees exact drug & acronym matches")
                if not sparse_hits:
                    st.info("No BM25 results.")
                for i, hit in enumerate(sparse_hits, 1):
                    src_f = os.path.basename(hit.get("source", "unknown"))
                    st.markdown(
                        f"""
                        <div class="source-box" style="border-left: 3px solid #818cf8;">
                            <div style="font-weight:700;color:#818cf8;margin-bottom:4px;">Rank #{i} · {src_f}</div>
                            <div class="source-text">{hit.get("text", "")[:320]}...</div>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )

            with col_h:
                st.markdown("#### 🔀 Fused RRF (Hybrid)")
                st.caption("Optimal synthesis without scale normalization")
                if not hybrid_hits:
                    st.info("No hybrid results.")
                for i, hit in enumerate(hybrid_hits, 1):
                    src_f = os.path.basename(hit.get("source", "unknown"))
                    score = hit.get("rrf_score", "–")
                    d_r = hit.get("dense_rank", "–")
                    b_r = hit.get("bm25_rank", "–")
                    st.markdown(
                        f"""
                        <div class="source-box" style="border-left: 3px solid #34d399;">
                            <div style="display:flex;justify-content:space-between;margin-bottom:4px;">
                                <span style="font-weight:700;color:#34d399;">Rank #{i} · {src_f}</span>
                                <span class="badge badge-emerald">RRF: {score}</span>
                            </div>
                            <div style="font-size:0.72rem;color:#94a3b8;margin-bottom:6px;">Dense #{d_r} · BM25 #{b_r}</div>
                            <div class="source-text">{hit.get("text", "")[:320]}...</div>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )


# ══════════════════════════════════════════════════════════════════════════════
#  TAB 3: Knowledge Base & Chunks
# ══════════════════════════════════════════════════════════════════════════════

with tab_kb:
    st.markdown("### 📑 Indexed Knowledge Base")
    st.caption("Inspect all active documents, chunks, and token character spans.")

    if not st.session_state.pipeline_ready or st.session_state.chunk_count == 0:
        st.info("No documents are currently indexed.")
    else:
        pipeline = st.session_state.pipeline
        docs = pipeline.vector_store._documents

        st.markdown(f"**Total Indexed Chunks:** `{len(docs)}` across `{len(st.session_state.ingested_files)}` documents.")

        filter_term = st.text_input("Filter chunks by keyword:", placeholder="e.g. Metformin, SGLT2, FEV1")

        filtered_docs = [
            (idx, d) for idx, d in enumerate(docs, 1)
            if not filter_term or filter_term.lower() in d.get("text", "").lower() or filter_term.lower() in d.get("source", "").lower()
        ]

        st.markdown(f"Displaying **{len(filtered_docs)}** matching chunks:")
        for idx, doc in filtered_docs[:30]:
            fname = os.path.basename(doc.get("source", "unknown"))
            char_start = doc.get("char_start", 0)
            text = doc.get("text", "")
            with st.expander(f"Chunk #{idx} · {fname} (Char {char_start} – {char_start + len(text)})"):
                st.code(text, language="markdown")


# ══════════════════════════════════════════════════════════════════════════════
#  TAB 4: Evaluation Dashboard (Day 6 RAGAS & Retrieval Metrics)
# ══════════════════════════════════════════════════════════════════════════════

with tab_eval:
    st.markdown("### 📊 RAG Evaluation Dashboard (RAGAS + Retrieval + Abstention)")
    st.caption(
        "Reads `evaluation/evaluation_results.json` produced by `python evaluation/run_evaluation.py`."
    )

    eval_results_path = Path(__file__).parent / "evaluation" / "evaluation_results.json"
    if not eval_results_path.exists():
        st.info(
            "No evaluation results found yet. Run `python evaluation/run_evaluation.py` in your terminal "
            "to evaluate the 18-question clinical dataset and populate this dashboard."
        )
    else:
        try:
            with open(eval_results_path, "r", encoding="utf-8") as f:
                eval_data = json.load(f)
        except Exception as e:
            st.error(f"Could not load evaluation results: {e}")
            eval_data = None

        if eval_data:
            e2e = eval_data.get("end_to_end", {})
            summ = e2e.get("summary", {})
            ret_comp = eval_data.get("retrieval_comparison", [])
            cat_summ = e2e.get("category_summary", {})
            per_q = e2e.get("per_question", [])

            st.caption(
                f"Last Run: `{eval_data.get('timestamp', '–')}` · "
                f"Corpus: `{eval_data.get('corpus', '–')}` · "
                f"Chunking: `{eval_data.get('chunking_strategy', '–')}` · "
                f"Questions: `{summ.get('total_questions', 0)}`"
            )

            # Aggregate KPI Cards
            m1, m2, m3, m4, m5, m6 = st.columns(6)
            m1.metric("Overall Pass", f"{summ.get('overall_pass_rate_pct', 0):.1f}%")
            m2.metric("Abstention Acc", f"{summ.get('abstention_accuracy_pct', 0):.1f}%")
            m3.metric("Faithfulness", f"{summ.get('avg_faithfulness', 0):.3f}")
            m4.metric("Answer Relevancy", f"{summ.get('avg_answer_relevancy', 0):.3f}")
            m5.metric("Recall@5", f"{summ.get('avg_recall_at_k', 0)*100:.1f}%")
            m6.metric("Mean MRR", f"{summ.get('avg_mrr', 0):.3f}")

            m7, m8, m9, m10 = st.columns(4)
            m7.metric("Context Precision", f"{summ.get('avg_context_precision', 0):.3f}")
            m8.metric("Context Recall", f"{summ.get('avg_context_recall', 0):.3f}")
            m9.metric("Avg Retrieval + Rerank", f"{summ.get('avg_retrieval_ms', 0) + summ.get('avg_rerank_ms', 0):.1f} ms")
            m10.metric("Avg LLM Latency", f"{summ.get('avg_llm_ms', 0):.0f} ms")

            if ret_comp:
                st.markdown("#### 🔀 Retrieval-Only Configuration Comparison")
                st.dataframe(
                    [
                        {
                            "Configuration": r["config_name"],
                            "Recall@5": f"{r['recall_at_k']*100:.1f}%",
                            "Precision@5": f"{r['precision_at_k']*100:.1f}%",
                            "MRR": round(r["mrr"], 3),
                            "nDCG@5": round(r["ndcg_at_k"], 3),
                            "Ctx Precision": f"{r['context_precision']*100:.1f}%",
                            "Retrieval (ms)": r["avg_retrieval_ms"],
                            "Rerank (ms)": r["avg_rerank_ms"],
                            "Total (ms)": r["avg_total_ms"],
                        }
                        for r in ret_comp
                    ],
                    use_container_width=True,
                    hide_index=True,
                )

            if cat_summ:
                st.markdown("#### 📂 Breakdown by Question Category")
                st.dataframe(
                    [
                        {
                            "Category": cat,
                            "Count": vals["count"],
                            "Pass Rate": f"{vals['pass_rate_pct']:.1f}%",
                            "Recall@5": f"{vals['avg_recall_at_k']*100:.1f}%",
                            "MRR": round(vals["avg_mrr"], 3),
                            "Faithfulness": round(vals["avg_faithfulness"], 3),
                            "Relevancy": round(vals["avg_answer_relevancy"], 3),
                        }
                        for cat, vals in cat_summ.items()
                    ],
                    use_container_width=True,
                    hide_index=True,
                )

            if per_q:
                st.markdown("#### 🧪 Per-Question Evaluation Breakdown")
                filter_opt = st.radio(
                    "Filter questions:",
                    options=["All", "Passed Only", "Failed Only", "Abstention Tests"],
                    horizontal=True,
                    key="eval_filter_radio",
                )
                filtered_q = [
                    q for q in per_q
                    if (
                        filter_opt == "All"
                        or (filter_opt == "Passed Only" and q["answer_metrics"]["passed"])
                        or (filter_opt == "Failed Only" and not q["answer_metrics"]["passed"])
                        or (filter_opt == "Abstention Tests" and q["expected_behavior"] == "abstain")
                    )
                ]
                for q in filtered_q:
                    am = q["answer_metrics"]
                    rm = q["retrieval_metrics"]
                    lat = q["latency_ms"]
                    badge = "✅ PASS" if am["passed"] else "❌ FAIL"
                    beh = "🚫 Abstain" if q["expected_behavior"] == "abstain" else "💬 Answer"
                    with st.expander(
                        f"{badge} · {q['id']} [{q['category']}] ({beh}) — {q['question']}",
                        expanded=False,
                    ):
                        c1, c2, c3, c4, c5 = st.columns(5)
                        c1.metric("Recall@5", f"{rm['recall_at_k']:.2f}")
                        c2.metric("MRR", f"{rm['mrr']:.2f}")
                        c3.metric("Faithfulness", f"{am['faithfulness']:.2f}")
                        c4.metric("Relevancy", f"{am['answer_relevancy']:.2f}")
                        c5.metric("Total Latency", f"{lat['total_ms']:.0f} ms")

                        st.markdown(f"**Ground Truth:** {q['ground_truth']}")
                        st.markdown(f"**Generated Answer:** {q['generated_answer']}")
                        if q.get("retrieved_contexts"):
                            st.caption(f"Retrieved {len(q['retrieved_contexts'])} chunk(s): {', '.join(str(x) for x in q.get('retrieved_chunk_ids', []))}")


# ══════════════════════════════════════════════════════════════════════════════
#  TAB 5: Architecture & Safety
# ══════════════════════════════════════════════════════════════════════════════

with tab_arch:
    st.markdown("### 🏗️ Technical Architecture & Clinical Safety Framework")
    
    st.markdown(
        """
        <div style="background:rgba(255,255,255,0.02);border:1px solid rgba(56,189,248,0.18);border-radius:14px;padding:1.4rem;margin-bottom:1.2rem;">
            <h4 style="color:#38bdf8;margin-top:0;">Why Hybrid Retrieval in Medicine?</h4>
            <p style="color:#94a3b8;font-size:0.92rem;line-height:1.6;">
                Medical domain queries suffer from a classic retrieval dilemma:
            </p>
            <ul style="color:#cbd5e1;font-size:0.9rem;line-height:1.7;">
                <li><strong>Dense Semantic Search (FAISS + MiniLM):</strong> Excels at conceptual understanding (e.g. mapping <em>"shortness of breath on exertion"</em> to <em>"progressive exertional dyspnea"</em>), but frequently misses specific numeric dosages, rare drug trade names, and genomic nomenclature.</li>
                <li><strong>Sparse Lexical Search (Okapi BM25):</strong> Pins exact term matches (e.g., <em>"SGLT2", "FEV1/FVC < 0.70", "eGFR < 30"</em>), but struggles with paraphrasing, symptom synonyms, and clinical narratives.</li>
                <li><strong>Reciprocal Rank Fusion (RRF):</strong> Fuses ranked lists without requiring score normalization across mismatched cosine and probability scales:</li>
            </ul>
            <div style="text-align:center;background:rgba(0,0,0,0.3);padding:1rem;border-radius:8px;font-family:monospace;color:#38bdf8;margin:1rem 0;">
                RRF_Score(d) = Σ [ 1 / ( k + rank_m(d) ) ] &nbsp;&nbsp;(where k = 60)
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    col_a1, col_a2 = st.columns(2)
    with col_a1:
        st.markdown(
            """
            #### ⚙️ Pipeline Specifications
            - **Chunking Strategy:** Recursive 512-character chunks with 64-character overlap for boundary preservation.
            - **Embedding Engine:** `sentence-transformers/all-MiniLM-L6-v2` (384-dimensional dense vectors).
            - **Dense Index:** `faiss.IndexFlatL2` for exact L2 nearest-neighbor search.
            - **Sparse Index:** Pure Okapi BM25 with term frequency, inverse document frequency, and document length normalization ($k_1=1.5, b=0.75$).
            - **Generative Models:** Groq Cloud LPU API (LLaMA-3.3 70B Versatile, LLaMA-3.1 8B Instant).
            """
        )
    with col_a2:
        st.markdown(
            """
            #### 🛡️ Clinical Guardrails
            - **Zero-Hallucination Strictness:** The system prompt constrains the LLM to only state facts supported by retrieved chunk context.
            - **Explicit Non-Finding Declarations:** If evidence is absent, the model explicitly responds: <em>"I don't have enough information to answer this question."</em>
            - **Multi-Level Provenance:** Every statement can be audited against its indexed chunk and source document.
            - **Safety Scope:** Not certified as a medical device (SaMD). Strictly for literature research and educational assistance.
            """
        )

# Footer
st.markdown(
    """
    <hr style="margin-top:2.5rem;border-color:rgba(56,189,248,0.12);">
    <div style="text-align:center;color:#64748b;font-size:0.8rem;padding-bottom:1rem;">
        🏥 <strong>Medical Hybrid RAG</strong> &nbsp;|&nbsp; Dense Vector + Sparse BM25 + Reciprocal Rank Fusion &nbsp;|&nbsp; Powered by Groq & Streamlit<br>
        <span style="color:#ef4444;">⚠️ Educational & Research Use Only · Not a Substitute for Professional Medical Advice</span>
    </div>
    """,
    unsafe_allow_html=True,
)
