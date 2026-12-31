# 🏥 Medical Hybrid RAG: Next-Gen Clinical Document Assistant

[![Python Version](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/)
[![Streamlit App](https://img.shields.io/badge/Streamlit-1.35%2B-FF4B4B.svg)](https://streamlit.io/)
[![FAISS](https://img.shields.io/badge/Vector_Store-FAISS-green.svg)](https://github.com/facebookresearch/faiss)
[![Groq](https://img.shields.io/badge/LLM_Inference-Groq_Cloud-orange.svg)](https://groq.com/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![PRs Welcome](https://img.shields.io/badge/PRs-welcome-brightgreen.svg)](CONTRIBUTING.md)

A production-grade, clinical-domain **Hybrid Retrieval-Augmented Generation (RAG)** system designed to query complex medical literature, clinical practice guidelines, pharmacotherapy references, and patient education protocols with zero-hallucination guardrails and sub-second inference.

By fusing **Dense Semantic Vector Search (FAISS + SentenceTransformers)** and **Sparse Lexical Retrieval (Okapi BM25)** via **Reciprocal Rank Fusion (RRF)**, this system guarantees both deep conceptual comprehension and exact keyword / dosage / biomarker precision.

---

## 🎯 30-Second Capstone Overview

- **Problem:** Standard clinical RAG demos fail in production due to cross-patient record leakage on unfiltered top-K retrieval, informal/abbreviated medical terminology mismatches (`LFT`, `eGFR`, `LVEF`, `CXR`), ungrounded numeric hallucinations, and fragile ephemeral server state.
- **Solution:** A multi-tenant, ACL-isolated **Clinical Hybrid RAG + Multi-Agent LangGraph Platform** enforcing fail-closed API authentication, pre-fusion metadata scoping (`patient_id`, `authorized_patient_ids`, `document_type`, `report_date`), deterministic abbreviation expansion with `SYN-XXX` drift guards, cross-encoder/metadata reranking, Pydantic v2 evidence grounding, SQLite-backed job/HITL persistence, and SSE streaming telemetry.

### Production Request Flow Architecture

```mermaid
flowchart LR
    CLIENT["FastAPI / Streamlit UI"] --> AUTH["Auth & Tenant Scope\n(API_KEY_SCOPES / 401 / 403)"]
    AUTH --> GUARD["Security Guard & Cache\n(OWASP + ACL-Scoped Cache)"]
    GUARD --> RET["Hybrid Retrieval Engine\n(FAISS + BM25 + Pre-Filters + Rerank)"]
    RET --> LLM["LLM Tier Routing & Fallback\n(KV Split + 429 Rotation + SSE)"]
    LLM --> GATE["Evidence Grounding & HITL Export\n(Pydantic v2 + Checkpoint + /export/report)"]
```

### Quick Start

```powershell
# 1. Create virtual environment & install dependencies
python -m venv venv
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt

# 2. Configure environment (copy template & add GROQ_API_KEY)
Copy-Item .env.example .env

# 3. Start FastAPI backend & Streamlit UI (or run offline CI suite)
uvicorn app.services.async_rag:app --host 0.0.0.0 --port 8000 --workers 1
streamlit run streamlit_app.py

# 4. Run full offline verification suite (36 tests, coverage >= 62%, lint, SAST)
pytest --cov=app --cov-fail-under=62 -v
```

### Engineering Highlights & Metrics (Days 1–29)

| Milestone | Key Engineering Outcomes | Verified Observed Metrics |
| :--- | :--- | :--- |
| **Day 26 — RAG Optimization** | Enriched clinical metadata (`report_id`, `document_type`, `report_date`), pre-fusion FAISS/BM25/Hybrid ACL filters, deterministic abbreviation expansion + `SYN-XXX` guard, batched reranking & bounded context budget | Cross-patient leak rate: **`0.6000` -> `0.0000`** · `Recall@5`: **`0.5000` -> `1.0000`** · Source accuracy: `1.0000` · Avg context chars reduced `3759.0` -> `2350.7` |
| **Day 27 — LLM Optimization** | `InferenceConfig` (`fast`/`balanced`/`synthesis`), KV-prefix `system`/`user` message split (`build_messages`), transient `429`/timeout model fallback rotation, bounded `evidence_context` repair, SSE `/query/stream` | **`0`** wasted repair calls on ACL leaks · SSE TTFT/TPS telemetry (`streaming_metrics`) · Multi-call token aggregation · Day 27 benchmark `5/5` (`100.0%`) |
| **Day 28 — Production Architecture** | SQLite `BackgroundIngestionQueue` (`Idempotency-Key` dedup + startup stale-job recovery), `PersistentMemorySaver` HITL checkpointer, atomic `.tmp -> os.replace` FAISS writes + `manifest.json`, `API_KEY_SCOPES`, fail-closed prod auth | Client escalation -> HTTP **`403`** · Unconfigured prod -> HTTP **`401`** · HITL checkpoints & job IDs survive simulated worker restarts · Day 28 benchmark `4/4` (`100.0%`) |
| **Day 29 — Release Readiness** | Lock-safe `.jsonl -> .jsonl.1` size rotation (`10 MB` default), `PersistentMemorySaver` thread pruning (`max_threads=200`), SSE client-disconnect cancellation (`cancel_ev`), tightened CI/Render gates | **`RELEASE_READY` (`4/4`)** · **`36/36` pytest passing** · **`70.63%`** `app/` coverage (CI floor `62%`) · `ruff=0` · `bandit -lll=0` |

### 2-Minute Live Demo Script

Run this end-to-end verification sequence against a running backend (`API_AUTH_KEY`, `API_KEY_SCOPES='{"demo-key":["SYN-001"]}'`, `APP_ENV=production`) or inspect the automated offline equivalent in [`benchmark_day29_production_readiness.py`](benchmark_day29_production_readiness.py):

1. **Readiness Check (`GET /health/ready`):** Verify `503` on cold empty index, transitioning cleanly to `200 ready` once indexed.
2. **Idempotent Async Ingestion (`POST /ingest/async`):** Submit `reset_index=true` without approval to show HTTP `409 HITL_APPROVAL_REQUIRED`, then send with `X-HITL-Approved: true` and `X-Idempotency-Key: demo-001` (`202` queued/completed; repeat requests return `deduplicated: true`).
3. **Tenant-Scoped SSE Streaming (`POST /query/stream`):** Stream `"What is SYN-001's HbA1c?"` with `X-API-Key: demo-key` (observing `metadata`, `token`, and `done` events with `ttft_ms`/`tokens_per_sec` -> `6.0%`), then show `"SYN-002"` escalation blocked with HTTP `403 TENANT_SCOPE_FORBIDDEN`.
4. **HITL Pause & Clinician Approval (`POST /query` -> `POST /review`):** Run with `multi_agent_rag=true` and `require_human_review=true` on `thread_id="demo-hitl"` (`approval_status: "pending"`), then approve via `POST /review` (`decision: "approved"`).
5. **Gated Clinical Export (`POST /export/report`):** Confirm `403 HITL_EXPORT_BLOCKED` before approval and `200 exported` (with persisted checkpoint state intact across server restarts) after approval.

---

## 📑 Table of Contents

- [30-Second Capstone Overview](#-30-second-capstone-overview)
- [2-Minute Live Demo Script](#2-minute-live-demo-script)

- [Why Hybrid RAG in Medicine?](#-why-hybrid-rag-in-medicine)
- [System Architecture](#-system-architecture)
- [Key Features](#-key-features)
- [Repository Structure](#-repository-structure)
- [Quickstart Guide](#-quickstart-guide)
  - [1. Prerequisites](#1-prerequisites)
  - [2. Installation](#2-installation)
  - [3. Environment Configuration](#3-environment-configuration)
  - [4. Launch Streamlit Web UI](#4-launch-streamlit-web-ui)
- [Command-Line Interface (CLI)](#-command-line-interface-cli)
- [Sample Clinical Knowledge Base](#-sample-clinical-knowledge-base)
- [Retrieval Benchmark & Methodology](#-retrieval-benchmark--methodology)
- [Safety & Medical Disclaimer](#-safety--medical-disclaimer)
- [License](#-license)

---

## 🩺 Why Hybrid RAG in Medicine?

Medical information retrieval presents unique challenges that pure vector search or pure keyword search cannot solve alone:

| Retrieval Method | Clinical Strengths | Clinical Limitations |
| :--- | :--- | :--- |
| **Dense Semantic Search**<br>*(FAISS + `all-MiniLM-L6-v2`)* | • Understands clinical synonyms and paraphrasing<br>• Maps symptoms to conditions (e.g. *"shortness of breath on exertion"* → *"progressive exertional dyspnea"*). | • Prone to semantic drift on exact numeric cutoffs (e.g. confusing `HbA1c ≥ 6.5%` with `HbA1c < 7.0%`).<br>• Struggles with rare drug trade names or gene symbols (`SGLT2`, `BRCA1`). |
| **Sparse Lexical Search**<br>*(Okapi BM25)* | • Pins exact drug names, dosages, and acronyms (`Metformin 1000mg`, `FEV1/FVC < 0.70`, `eGFR < 30`).<br>• Zero hallucination on exact term matching. | • Completely blind to vocabulary mismatch (misses *"renal failure"* if document only says *"kidney impairment"*).<br>• Lacks semantic and context awareness. |
| **Hybrid RRF Fusion**<br>*(Dense + Sparse + RRF)* | **Combines both:** Exact biomarker and drug name precision **plus** deep semantic symptom understanding without arbitrary score calibration. | – |

### Reciprocal Rank Fusion (RRF) Formula
RRF merges ranked lists from heterogeneous retrieval systems without needing score normalization:

$$\text{RRF Score}(d) = \sum_{m \in M} \frac{1}{k + r_m(d)}$$

Where:
- $M = \{\text{Dense Retriever (FAISS)}, \text{Sparse Retriever (BM25)}\}$
- $r_m(d)$ is the document rank in retriever $m$ (1-indexed)
- $k = 60$ (smoothing constant, configurable in UI/CLI)

---

## 🏗️ System Architecture

```mermaid
flowchart TD
    subgraph INGESTION["1. Day 4 Advanced Chunking & Ingestion"]
        DOCS["Raw Clinical Documents\n(PDF, DOCX, TXT, MD)"] --> STRAT{"Chunking Strategy"}
        STRAT -->|fixed| FIXED["DocumentProcessor\n(768 chars / 128 overlap)"]
        STRAT -->|parent_child| PC["ParentChildChunker\n(1600 Parent / 350 Child)"]
        STRAT -->|contextual| CTX["ContextualChunker\n(LLM Header -> enriched_text)"]
        STRAT -->|semantic| SEM["SemanticChunker\n(Embedding Shift + Atomic Tables)"]
    end

    subgraph INDEXING["2. Dual-Path Indexing & Parent Store"]
        FIXED --> DENSE_PATH["Dense Vector Path"]
        PC -->|Children Only| DENSE_PATH
        CTX -->|enriched_text| DENSE_PATH
        SEM --> DENSE_PATH
        FIXED --> SPARSE_PATH["Sparse Lexical Path"]
        PC -->|Children Only| SPARSE_PATH
        CTX -->|enriched_text| SPARSE_PATH
        SEM --> SPARSE_PATH
        PC -.->|parent_store.json| PSTORE[("Parent Chunk Store")]
        DENSE_PATH --> ST["SentenceTransformers\n(all-MiniLM-L6-v2)"] --> FAISS[("FAISS Vector Index\n(IndexFlatL2)")]
        SPARSE_PATH --> BM25[("Okapi BM25\nInverted Index")]
    end

    subgraph PHASE3["3. Phase 3 Query Intelligence & Hybrid Retrieval"]
        QUERY(["Clinician Query"]) --> RW["QueryRewriter (Optional)\nLayman -> Clinical Terms"]
        RW --> MQ{"Retrieval Path"}
        MQ -->|Standard / Multi-Query| SUB["MultiQueryRetriever\n(3-4 Sub-Queries + Hybrid RRF)"]
        MQ -->|HyDE Toggle| HYDE["HyDERetriever\n(Hypothetical Excerpt -> Dense Vector)"]
        FAISS -.-> SUB
        BM25 -.-> SUB
        FAISS -.-> HYDE
        SUB --> DEDUP["Deduplication + RRF (k=60)"]
        HYDE --> DEDUP
        DEDUP --> RR["CrossEncoderReranker (Optional)\n(ms-marco-MiniLM-L-6-v2)"]
        RR --> PMAP["Parent-Child Mapper\n(Map Children -> Deduplicated Parents)"]
        PSTORE -.-> PMAP
        PMAP --> TOPK["Top-K Real Evidence Chunks\n(Clean original_text + Metadata)"]
    end

    subgraph GENERATION["4. Guardrailed Generation"]
        TOPK --> PROMPT["Context-Augmented Prompt\n(Real Chunks Only — HyDE & Headers Excluded)"]
        QUERY --> PROMPT
        PROMPT --> GROQ["Groq LPU Engine\n(qwen/qwen3.8-27b / Dynamic)"]
        GROQ --> STREAM["Streaming Clinical Answer\n+ Verified Source Citations"]
    end
```

---

## ✨ Key Features

- **🧩 Day 4 Advanced Clinical Chunking Strategies**:
  - **Fixed-Size (`document_processor.py`)**: Baseline `768`-char chunks with `128`-char overlap and automatic clinical metadata extraction (`patient_id`, `document_id`, `page_number`, `section`).
  - **Parent-Child (`parent_child_chunker.py`)**: Indexes compact `350`-char child chunks (`60`-char overlap) for razor-sharp matching while mapping hits back to deduplicated `1600`-char parent chunks persisted in `parent_store.json`—preserving the highest child score per parent.
  - **Contextual Retrieval (`contextual_chunker.py`)**: Uses `GroqLLM` (with SHA-256 disk caching + deterministic fallback) to prepend a factual 1–2 sentence context header into `enriched_text` for FAISS & BM25 indexing while keeping `original_text` clean for `build_prompt` and UI citations.
  - **Semantic Chunking (`semantic_chunker.py`)**: Uses `all-MiniLM-L6-v2` cosine similarity shift detection combined with atomic Markdown table & multi-line lab panel preservation so lab values never split from their units or reference ranges.
- **🧠 Phase 3 Query Intelligence Pipeline**:
  - **Clinical Query Rewriting (`query_rewriter.py`)**: Expands vague/layman queries (e.g., *"heart pumping percentage"* → *"left ventricular ejection fraction (LVEF)"*) while preserving patient IDs (`SYN-001`–`SYN-003`) and intent.
  - **Multi-Query Expansion & RRF (`multi_query.py`)**: Generates 3–4 complementary medical search perspectives, runs Hybrid retrieval on each, fuses ranked lists via RRF (`k=60`), and deduplicates overlapping chunks.
  - **Cross-Encoder Reranking (`reranker.py`)**: Jointly scores `(query, chunk)` pairs using `cross-encoder/ms-marco-MiniLM-L-6-v2` to elevate exact evidence chunks before LLM generation.
  - **HyDE Retrieval (`hyde.py`)**: Generates a hypothetical clinical excerpt strictly for dense vector similarity search—with a hard guardrail ensuring hypothetical text never enters the final answer prompt.
- **🔀 Three Retrieval Modes at Runtime**:
  - `Hybrid (Dense + BM25 via RRF)` – Maximum recall and precision.
  - `Dense Only (FAISS)` – Semantic exploratory search.
  - `Sparse Only (BM25)` – Strict keyword and abbreviation lookup.
- **⚡ Ultra-Fast Generation via Groq Cloud**:
  - Dynamic model discovery from your Groq account (`qwen/qwen3.8-27b`, `openai/gpt-oss-120b`, `openai/gpt-oss-20b`, etc.) with automatic fallback.
- **💻 Interactive Streamlit Clinical Cockpit**:
  - **Clinical Consultation**: Streaming conversational interface with verified citation accordions (`Rerank`, `RRF`, `Dense`, and `BM25` badges).
  - **Query Intelligence & Trace Debug**: Expandable per-turn panel displaying original vs rewritten queries, generated sub-queries, HyDE passage (isolated from final prompt), filtered chunk counts, active `RetrievalConfig`, and per-stage latency (`Rewrite ms`, `Retrieval ms`, `Rerank ms`, `LLM ms`).
  - **Retrieval Comparison Studio**: Side-by-side benchmark comparing FAISS hits vs BM25 hits vs RRF fused ranks.
  - **Knowledge Base Inspector**: Real-time explorer of indexed chunks, character offsets, and source files.
  - **Evaluation Dashboard**: Built-in Day 6 dashboard reading `evaluation/evaluation_results.json` to display RAGAS KPIs, retrieval config comparisons, category breakdowns, and per-question pass/fail + abstention audits.
- **🛡️ Strict Medical Guardrails**:
  - System prompt enforces zero-hallucination: answers must be explicitly derived from retrieved context.
  - Mandates explicit abstention when literature is insufficient.
- **⚡ Day 7 Production Engineering (`SemanticCache`, Async FastAPI, Batch Ingestion & PHI-Safe Telemetry)**:
  - **Document- & Entity-Aware Semantic Cache (`app/cache/semantic_cache.py`)**: Embeds queries with `all-MiniLM-L6-v2` (default `0.90` cosine threshold, LRU + TTL eviction) while isolating patient/record IDs (`SYN-001` vs. `SYN-002`) and automatically invalidating entries on `corpus_fingerprint` changes.
  - **Concurrent Batch Ingestion (`app/ingestion/batch_processor.py`)**: Parses/chunks files concurrently (`ThreadPoolExecutor`) with `batch_size=32` embedding throughput and graceful skipping of corrupted files.
  - **Reliability Guards (`app/services/reliability.py`)**: Enforces query/parameter validation (`HTTP 422`), exponential backoff + jitter retries, non-blocking timeouts, and grounded evidence excerpt fallbacks.
  - **Async FastAPI Backend (`app/services/async_rag.py`)**: Exposes `GET /health`, `POST /query`, and `POST /ingest` via `asyncio.to_thread` without blocking the event loop.
  - **PHI-Safe Observability (`app/monitoring/rag_logger.py`)**: Emits structured JSONL telemetry to `logs/rag_events.jsonl` using SHA-256 query hashes—never logging raw clinical queries, patient records, or API keys—while tracking rolling P50/P95 latencies, hit rates, and error rates.
- **🧭 Day 8 Adaptive & Corrective RAG (`QueryRouter`, `CorrectiveRetriever`, `AdaptiveRetriever`)**:
  - **Clinical Safety Query Router (`app/routing/query_router.py`)**: Classifies queries into `"general"`, `"medical_record"`, `"multi_hop"`, or `"unknown"` with deterministic entity/clinical rules + optional LLM fallback, guaranteeing medical queries never route to `"general"`.
  - **Corrective RAG Evaluator (`app/retrieval/corrective_retriever.py`)**: Grades evidence on calibrated `[0, 1]` scores, multi-hop entity completeness, and documentation-gap detection (`"correct"` / `"ambiguous"` / `"incorrect"`), triggering **at most 1 retry (`max_retries=1`)** via `QueryRewriter` before strictly abstaining on missing clinical records.
  - **Adaptive Retrieval Controller (`app/retrieval/adaptive_retriever.py`)**: Bypasses retrieval on `"general"` queries, runs Hybrid+RRF+Rerank+CRAG on `"medical_record"`, runs Multi-Query+expanded pool+CRAG on `"multi_hop"`, and captures step-level trace timings (`routing_ms`, `retrieval_ms`, `evaluation_ms`, `corrective_ms`).
- **🕸️ Day 9 GraphRAG & Medical Knowledge Graph (`app/graph/`)**:
  - **Neo4j Client & Snapshot Fallback (`neo4j_connection.py`)**: Loads `NEO4J_URI`, `NEO4J_USERNAME`, and `NEO4J_PASSWORD` from `.env`, degrading cleanly to `scratch/medical_graph_snapshot.json` when Neo4j is unconfigured or offline.
  - **Strict Idempotent Graph Builder (`build_graph.py`)**: Populates `Patient`, `Report`, `Test`, `Finding`, `Organism`, and `Medication` nodes (`HAS_REPORT`, `CONTAINS_TEST`, `HAS_FINDING`, `IDENTIFIES`, `TAKES`) via idempotent `MERGE` Cypher strictly from documented facts (zero unverified diagnoses or missing tests).
  - **Hybrid Graph Retriever (`graph_retriever.py`)**: Detects ranking (`highest HbA1c`, `lowest oxygen saturation`), multi-patient comparisons, and organism/medication traversals via parameterized Cypher (or JSON fallback) and merges graph triples alongside Hybrid + Reranker passages.
- **🤖 Day 10 Agentic RAG & Tool Calling (`app/tools/`, `app/agent/`)**:
  - **Modular Tool Registry (`app/tools/retrieval_tools.py`, `app/agent/tool_registry.py`)**: Exposes typed `vector_search`, `bm25_search`, `hybrid_search`, and `graph_search` tools with OpenAI-style JSON schemas, strict parameter validation (`query`, `top_k`, `patient_id`), and full execution telemetry.
  - **Hybrid Decision Engine (`app/agent/decision_engine.py`)**: Supports both predictable deterministic routing (`choose_tool`) and schema-validated Groq LLM function calling (`llm_tool_calling`), falling back safely to rules on malformed output or clinical bypass attempts.
  - **Bounded Agent Controller (`app/agent/rag_agent.py`)**: Executes a stateful `decide -> validate -> retrieve -> evaluate -> retry (max 1) -> answer/abstain` loop (`max_retries=1`, `max_tool_calls=2`) preserving patient ID isolation.
- **🧩 Day 11 Multi-Agent LangGraph Orchestration (`app/agents/`, `app/orchestration/`)**:
  - **Shared Typed State & Compiled Graph (`state.py`, `workflow.py`)**: `StateGraph(MedicalAgentState)` with nodes `retrieve`, `analyze`, `respond` routed by `SupervisorAgent` (`max_steps=4`, max 1 execution per node).
  - **Patient-Isolated Specialized Nodes (`retrieval_agent.py`, `analysis_agent.py`, `response_agent.py`)**: Single-patient `patient_id` scoping + validated multi-patient `patient_ids` comparisons reusing Day 10 tools + `RetrievalEvaluator`, `GroqLLM` clinical synthesis (short-circuiting at 0 LLM calls when evidence is insufficient), and controlled abstention validation.
- **🧠 Day 12 Thread Memory, LangGraph Checkpointing & Human-in-the-Loop Review (`app/memory/`, `review_agent.py`, `checkpointing.py`)**:
  - **Thread-Scoped Conversation Memory (`app/memory/conversation_memory.py`)**: Resolves multi-turn follow-up coreferences (`"Is that value elevated?"`, `"What was the patient's glucose level?"`, `"Compare those two values."`) strictly inside isolated `thread_id` namespaces while enforcing `authorized_patient_ids` ACLs.
  - **LangGraph Checkpointing (`app/orchestration/checkpointing.py`)**: Compiles `StateGraph` with `MemorySaver()` (`compile_with_memory`) + `add_messages` reducer for inspectable, recoverable per-thread state (`get_state(config)`).
  - **Human-in-the-Loop Review (`app/agents/review_agent.py`)**: Optional `require_human_review=True` gate pausing via LangGraph `interrupt(...)` (`approval_status="pending"`) and resuming with `Command(resume={"decision": "approved" | "rejected", ...})` across Python, FastAPI (`POST /review`), and Streamlit UI.

---

## 📂 Repository Structure

```
medical hybrid rag/
├── app/
│   ├── __init__.py
│   ├── main.py                     # CLI entry point (ingest & query)
│   ├── agent/
│   │   ├── __init__.py
│   │   ├── agent_state.py          # Typed AgentState dataclass/dict & loop limits
│   │   ├── decision_engine.py      # Rule baseline + validated Groq LLM tool caller
│   │   ├── rag_agent.py            # Stateful MedicalRAGAgent (max 2 calls, 1 retry)
│   │   └── tool_registry.py        # OpenAI JSON schemas, arg validation & call audit
│   ├── agents/
│   │   ├── __init__.py
│   │   ├── supervisor_agent.py     # Day 11 patient auth, task routing & max_steps=4 cap
│   │   ├── retrieval_agent.py      # Patient-isolated Day 10 tools + RetrievalEvaluator
│   │   ├── analysis_agent.py       # Grounded GroqLLM clinical synthesis + short-circuit
│   │   ├── response_agent.py       # Final validation & controlled abstention formatter
│   │   └── review_agent.py         # Day 12 HITL review gate via LangGraph interrupt()
│   ├── cache/
│   │   ├── __init__.py
│   │   └── semantic_cache.py       # Document- & entity-aware SemanticCache + ExactMatchCache
│   ├── graph/
│   │   ├── __init__.py
│   │   ├── neo4j_connection.py     # Env-configured Neo4j driver + offline snapshot fallback
│   │   ├── build_graph.py          # Idempotent MERGE schema builder + JSON snapshot exporter
│   │   └── graph_retriever.py      # GraphRetriever & HybridGraphRetriever Cypher traversal
│   ├── ingestion/
│   │   ├── __init__.py
│   │   ├── document_processor.py   # Multi-format parser, metadata extractor & fixed chunker
│   │   ├── parent_child_chunker.py # Hierarchical 1600/350 Parent-Child chunker + mapper
│   │   ├── contextual_chunker.py   # LLM context-header enrichment (cached + fallback)
│   │   ├── semantic_chunker.py     # Embedding-shift + atomic table/lab chunker
│   │   └── batch_processor.py      # Concurrent multi-file batch-32 ingestion orchestrator
│   ├── llm/
│   │   ├── __init__.py
│   │   └── groq_llm.py             # Groq API client with streaming & token usage
│   ├── memory/
│   │   ├── __init__.py
│   │   └── conversation_memory.py  # Thread-isolated follow-up memory & patient ACLs
│   ├── monitoring/
│   │   ├── __init__.py
│   │   └── rag_logger.py           # PHI-safe JSONL observability & rolling P50/P95 metrics
│   ├── orchestration/
│   │   ├── __init__.py
│   │   ├── checkpointing.py        # MemorySaver checkpointer & thread state inspector
│   │   ├── state.py                # Shared MedicalAgentState + add_messages & HITL fields
│   │   └── workflow.py             # Compiled checkpointed LangGraph + resume_review()
│   ├── rag/
│   │   ├── __init__.py
│   │   ├── pipeline.py             # End-to-end RAG orchestrator (cache, validation, trace)
│   │   └── prompt.py               # Medical system prompt & context builder
│   ├── services/
│   │   ├── __init__.py
│   │   ├── reliability.py          # Input validation, retries, timeouts & degraded fallback
│   │   └── async_rag.py            # Async FastAPI backend (/health, /query, /ingest)
│   ├── retrieval/
│   │   ├── __init__.py
│   │   ├── retrieval_config.py     # Day 5 RetrievalConfig dataclass & defaults
│   │   ├── dense_retriever.py      # FAISS similarity search + [0,1] cosine score API
│   │   ├── bm25_retriever.py       # Okapi BM25 term frequency, IDF & normalized scoring
│   │   ├── hybrid_retriever.py     # RRF & min-max normalized weighted fusion
│   │   ├── query_rewriter.py       # Layman -> clinical search query rewriter
│   │   ├── multi_query.py          # Multi-query expansion + RRF + dedup + rerank
│   │   ├── reranker.py             # CrossEncoder (logit + sigmoid prob) reranker
│   │   ├── corrective_retriever.py # Day 8 CRAG evidence evaluator + 1-retry controller
│   │   ├── adaptive_retriever.py   # Day 8 Adaptive RAG route/strategy/CRAG orchestrator
│   │   └── hyde.py                 # Hypothetical Document Embeddings retriever
│   ├── routing/
│   │   ├── __init__.py
│   │   └── query_router.py         # Day 8 4-route clinical safety QueryRouter
│   ├── tools/
│   │   ├── __init__.py
│   │   └── retrieval_tools.py      # Dense, BM25, Hybrid+Rerank & Graph search tools
│   └── vectorstore/
│       ├── __init__.py
│       ├── vector_store.py         # Abstract VectorStore interface
│       └── faiss_store.py          # Concrete FAISS FlatL2 + parent_store.json persistence
├── data/                           # Curated clinical guidelines & synthetic records
│   ├── SYN-001_preventive_health_aarav_mehta.md
│   ├── SYN-002_cardiology_nila_raman.md
│   ├── SYN-003_respiratory_dev_iyer.md
│   ├── synthetic_medical_reports.md
│   ├── asthma_copd_management.md
│   ├── hypertension_clinical_protocol.md
│   └── type_2_diabetes_guidelines.md
├── evaluation/
│   ├── evaluation_dataset.json     # Day 6 18-question ground-truth & abstention suite
│   ├── retrieval_metrics.py        # Recall@K, Precision@K, MRR, nDCG@K, Ctx Prec/Rec
│   ├── answer_metrics.py           # RAGAS (Groq + HF embeddings) & deterministic fallback
│   ├── rag_evaluator.py            # End-to-end RAG evaluation orchestrator
│   ├── run_evaluation.py           # Day 6 CLI evaluation runner
│   ├── evaluation_results.json     # Structured Day 6 evaluation output
│   └── chunking_evaluation.py      # Day 4 4-strategy chunking benchmark suite
├── benchmark_day3.py               # Phase 3 10-question evaluation & latency suite
├── benchmark_day7.py               # Day 7 cache, batching, async API & PHI audit suite
├── benchmark_day8.py               # Day 8 Adaptive RAG, routing & CRAG suite
├── benchmark_day9.py               # Day 9 Knowledge Graph & GraphRAG benchmark suite
├── benchmark_day10.py              # Day 10 Traditional vs Agentic RAG benchmark suite
├── benchmark_day11.py              # Day 11 Single-Agent vs Multi-Agent LangGraph suite
├── benchmark_day12.py              # Day 12 Memory, Checkpointing & HITL verification suite
├── retrieval_config.py             # Root re-export of RETRIEVAL_CONFIG & RetrievalConfig
├── retrieval_experiments.py        # Day 5 5-sweep retrieval optimization runner
├── .env.example                    # Environment variable template
├── .gitignore                      # Production-grade git exclusion rules
├── LICENSE                         # MIT License
├── README.md                       # Comprehensive documentation
├── requirements.txt                # Pinned production dependencies
└── streamlit_app.py                # Streamlit clinical web application
```

---

## 🚀 Quickstart Guide

### 1. Prerequisites
- Python 3.10, 3.11, or 3.12
- Free Groq API Key from [console.groq.com](https://console.groq.com)

### 2. Installation

Clone the repository and create a virtual environment:

```bash
# Clone the repository
git clone https://github.com/your-username/medical-hybrid-rag.git
cd medical-hybrid-rag

# Create virtual environment
python -m venv venv

# Activate virtual environment
# On Windows (PowerShell):
.\venv\Scripts\Activate.ps1
# On macOS / Linux:
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt
```

### 3. Environment Configuration

Copy `.env.example` to `.env` and insert your Groq API key:

```bash
cp .env.example .env
```

Edit `.env`:
```ini
GROQ_API_KEY=gsk_your_actual_groq_api_key_here
```

### 4. Launch Streamlit Web UI

Run the Streamlit application:

```bash
streamlit run streamlit_app.py
```

### 5. Launch Async FastAPI Backend

Start the production asynchronous REST API:

```bash
uvicorn app.services.async_rag:app --host 0.0.0.0 --port 8000
```

- `GET /health`: Service health, indexed chunks, active corpus fingerprint, cache stats, and rolling telemetry
- `POST /query`: Validated clinical RAG endpoint with Semantic Cache, retries, and latency breakdown
- `POST /ingest`: Async concurrent batch document ingestion (`batch_size=32`) with automatic cache invalidation

Open your browser at `http://localhost:8501`.

1. In the sidebar, click **"📥 Index Bundled Clinical Data"** to immediately index the curated clinical guidelines.
2. Select any sample query chip (e.g. *Metformin renal dosing*, *Asthma vs COPD spirometry*) or ask any custom medical question!

---

## 💻 Command-Line Interface (CLI)

The project includes a full-featured CLI for headless execution, automated batch testing, and scripting.

### Ingest Documents
Index an entire directory or single file into the FAISS and BM25 databases:

```bash
# Ingest the bundled clinical data directory (default)
python app/main.py ingest

# Ingest custom path
python app/main.py ingest --data-dir /path/to/medical/pdfs
```

### Query via CLI
Ask questions directly from your terminal with optional retrieval mode selection:

```bash
# Standard Hybrid Query (Dense + BM25 via RRF)
python app/main.py query "What are the first-line antihypertensive classes in pregnancy?"

# Compare with Dense-Only (FAISS)
python app/main.py query "What is the Rule of 15 for hypoglycemia?" --mode dense --top-k 5

# Compare with Sparse-Only (BM25 Keyword)
python app/main.py query "What are the contraindications for SGLT2 inhibitors?" --mode sparse
```

---

## 📚 Sample Clinical Knowledge Base

The repository includes three evidence-based clinical practice guidelines in `data/` for immediate out-of-the-box exploration:

1. **`type_2_diabetes_guidelines.md`**:
   - ADA diagnostic thresholds (HbA1c ≥ 6.5%, FPG ≥ 126 mg/dL, 2-hr OGTT ≥ 200 mg/dL).
   - Metformin titration, eGFR contraindication cutoffs (< 30 mL/min/1.73m²), and lactic acidosis risk.
   - SGLT2 inhibitors (Empagliflozin, Dapagliflozin) and GLP-1 receptor agonists (Semaglutide) in ASCVD/CKD.
   - Rule of 15 hypoglycemia rescue protocol.
2. **`hypertension_clinical_protocol.md`**:
   - ACC/AHA blood pressure classifications (Normal, Elevated, Stage 1, Stage 2, Hypertensive Crisis).
   - First-line classes: Thiazides (Chlorthalidone vs HCTZ), ACE inhibitors, ARBs, and CCBs.
   - Differential management for Black patients, CKD, and Pregnancy (Labetalol, Nifedipine, Methyldopa).
   - Hypertensive Emergency (target organ damage) vs Urgency management.
3. **`asthma_copd_management.md`**:
   - Spirometric differential diagnosis (FEV1 reversibility > 12% & > 200mL vs fixed FEV1/FVC < 0.70).
   - GINA 2023 MART therapy (low-dose ICS-formoterol as preferred reliever).
   - GOLD 2023 ABE groups (LABA, LAMA, and triple therapy with ICS).
   - Acute exacerbation protocols and distinct oxygen saturation targets (**SpO2 88–92% in COPD** vs **93–95% in Asthma**).

---

## 🔬 Day 3 Phase 3 Benchmark & Methodology

Run the automated 10-question evaluation suite across all 5 retrieval strategies against the Synthetic Medical Reports corpus (`SYN-001`, `SYN-002`, `SYN-003`):

```bash
python benchmark_day3.py
```

The benchmark evaluates terminology gaps (*"heart pumping percentage"*, *"is sugar high"*, *"kidney function"*, *"inflammation marker"*), direct clinical lookups, multi-hop cross-patient comparisons, and intentional abstention gaps.

### Observed Benchmark Results (`synthetic_medical_reports.md`, 17 chunks, `top_k=5`, `rrf_k=60`, `qwen/qwen3.8-27b`)

| Configuration | Chunk Recall | Answer Accuracy | Abstention (Exact Match) | Avg Rewrite (ms) | Avg Retrieval (ms) | Avg Rerank (ms) | Avg LLM (ms) | Avg Total (ms) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **(a) Original Hybrid** | 58.3% | 50.0% | 50.0%\* | 0.0 | 10.3 | 0.0 | 4142.9 | 4153.2 |
| **(b) Rewritten + Hybrid** | 80.0% | 70.0% | 100.0% | 1296.3 | 11.4 | 0.0 | 11392.6 | 12700.2 |
| **(c) Multi-Query + RRF + Hybrid** | 55.0% | 60.0% | 100.0% | 0.0 | 685.4 | 0.0 | 11018.8 | 11704.2 |
| **(d) Multi-Query + RRF + Reranker** | **88.3%** | **80.0%** | 50.0%\* | 0.0 | 550.9 | 469.4 | 11282.1 | 12302.4 |
| **(e) HyDE + Hybrid** | 68.3% | 60.0% | 100.0% | 0.0 | 513.8 | 0.0 | 10464.1 | 10977.9 |

*\*Note on Q9 abstention (`"Was an exercise stress test already performed for Nila Raman?"`): in configurations (a) and (d), the LLM accurately abstained by stating `"The context explicitly states that the corpus does not contain an exercise stress-test result for SYN-002"`, which represents 100% clinical abstention behavior across all 5 strategies despite missing the exact substring `"no stress-test result"`.*

### Key Findings
- **Terminology Gap Resolution:** **Original Hybrid** missed layman queries like *"heart pumping percentage"* (`0.00` chunk recall) and *"kidney function"* (`0.00` chunk recall), whereas **Query Rewriting** lifted chunk recall from `58.3%` → `80.0%` and answer accuracy from `50.0%` → `70.0%`.
- **Multi-Query + Cross-Encoder Reranking:** Combining multi-perspective RRF expansion with `cross-encoder/ms-marco-MiniLM-L-6-v2` achieved the highest overall **Chunk Recall (`88.3%`)** and **Answer Accuracy (`80.0%`)**, successfully resolving multi-patient LDL comparisons (`Q8`) that single-query methods missed—at only `~469 ms` rerank overhead.
- **HyDE Isolation Guardrail:** Verified programmatically in `benchmark_day3.py` that HyDE's hypothetical passage improves retrieval recall (`58.3%` → `68.3%`) while never entering `build_prompt()`.

You can also inspect side-by-side Dense vs Sparse vs RRF behavior interactively in the **"🔬 Retrieval Comparison & RRF Studio"** tab and inspect live rewrite/sub-query/rerank traces in **"🔍 Query Intelligence & Trace Debug"** in the Streamlit UI.

---

## 🧩 Day 4 Chunking Strategies Evaluation

Run the automated 6-question evaluation comparing all 4 chunking strategies (`fixed`, `parent_child`, `contextual`, `semantic`) on `data/synthetic_medical_reports.md`:

```bash
python evaluation/chunking_evaluation.py
```

The evaluation tests patient-specific lab retrieval (`SYN-001` HbA1c + reference range, full lipid panel), cardiology ECG/echocardiogram & 3-hour troponin (`SYN-002`), and respiratory sputum culture + treatment/follow-up (`SYN-003`) using baseline Hybrid retrieval (`top_k=5`, `rrf_k=60`, `qwen/qwen3.8-27b`).

### Observed Chunking Comparison Table (`synthetic_medical_reports.md`)

| Strategy | Indexed Chunks (Parents) | Recall@5 | MRR@5 | Context Precision@5 | Numeric Accuracy | Citation Accuracy | Avg Retrieval (ms) | Avg LLM (ms) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`fixed`** | 17 | 33.3% | 0.061 | 46.7% | 33.3% | 33.3% | 21.1 | 1001.9 |
| **`parent_child`** | 42 (8) | 83.3% | 0.450 | 50.0% | 83.3% | 83.3% | 25.0 | 15192.4 |
| **`contextual`** | 17 | **91.7%** | **0.597** | **60.0%** | **100.0%** | **100.0%** | 16.2 | 8792.1 |
| **`semantic`** | 13 | 41.7% | 0.132 | 56.7% | 33.3% | 33.3% | **14.5** | 8640.2 |

### Key Takeaways
- **Why `fixed` struggles (`33.3%` Numeric Accuracy):** Arbitrary `768`-character splits separate clinical sub-sections (e.g., *Laboratory results*, *Investigations*) from their patient record header (`SYN-001`, `SYN-002`, `SYN-003`), causing queries targeting `"Patient SYN-001"` to miss downstream lab chunks.
- **Why `parent_child` boosts recall (`83.3%` Recall@5 / `83.3%` Accuracy):** Small `350`-char child chunks match specific lab/ECG lines accurately and map back to `1600`-char deduplicated parent chunks, giving the LLM complete surrounding context with only `25.0 ms` retrieval latency.
- **Why `contextual` leads (`100.0%` Numeric & Citation Accuracy):** Prepending a factual 1–2 sentence document/patient/section header to `enriched_text` binds every lab value and investigation to its patient ID during FAISS & BM25 indexing—achieving **91.7% Recall@5** and **0.597 MRR@5** while keeping `original_text` clean for citations.
- **Why `semantic` improves precision (`56.7%` vs `46.7%`):** Atomic table/lab preservation prevents numeric values from splitting away from reference ranges at the lowest retrieval latency (`14.5 ms`), though downstream sub-sections still benefit from contextual headers when queried by patient ID.

---

## 🎯 Day 5 Retrieval Optimization & Tuning

Centralized configuration lives in [`retrieval_config.py`](retrieval_config.py) (`RetrievalConfig` / `RETRIEVAL_CONFIG`), supporting all 5 retrieval modes (`dense`, `bm25`, `hybrid_weighted`, `hybrid_rrf`, `hybrid_rrf_rerank`), score-scale-aware `min_relevance_threshold` filtering, and safe 0-chunk short-circuit abstention.

Run the 5 controlled parameter sweeps across the 8 clinical evaluation questions (`SYN-001`, `SYN-002`, `SYN-003`, multi-patient oxygen saturation comparison, and missing coronary angiography abstention):

```bash
python retrieval_experiments.py
```

### Sweep A — Retrieval Modes (`final_top_k=5`, `contextual` chunks)

| Mode | Recall@5 | Precision@5 | MRR | nDCG@5 | Avg Ret (ms) | Avg Rerank (ms) | Avg Total (ms) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`dense`** | 95.8% | 35.0% | **0.906** | 0.831 | 10.34 | 0.00 | 10.38 |
| **`bm25`** | 83.3% | 32.5% | 0.531 | 0.562 | **0.05** | 0.00 | **0.07** |
| **`hybrid_weighted` ($\alpha=0.5$)** | 95.8% | **40.0%** | 0.825 | **0.850** | 7.33 | 0.00 | 7.36 |
| **`hybrid_rrf` ($k=60$)** | 95.8% | 37.5% | 0.833 | 0.809 | 7.58 | 0.00 | 7.62 |
| **`hybrid_rrf_rerank`** | 95.8% | **40.0%** | 0.844 | 0.822 | 8.20 | 487.19 | 495.44 |

### Sweep B — Top-K Tuning (`hybrid_rrf`)

| `final_top_k` | Recall@K | Precision@K | MRR | nDCG@K | Avg Total (ms) |
| :---: | :---: | :---: | :---: | :---: | :---: |
| **3** | 91.7% | **50.0%** | 0.833 | 0.796 | 7.28 |
| **5** | 95.8% | 37.5% | 0.833 | 0.809 | 6.96 |
| **8** | 95.8% | 25.0% | 0.833 | 0.832 | 6.34 |
| **10** | 95.8% | 20.0% | 0.833 | 0.832 | 7.12 |
| **15** | **100.0%** | 15.0% | 0.825 | **0.877** | 7.53 |

### Sweep C — Relevance Threshold Filtering (Scale-Aware `[0, 1]`)

| Configuration | Threshold | Avg Filtered | Recall@5 | Precision@5 | MRR | nDCG@5 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`dense` (`dense_cosine_sim`)** | `0.30` | 0.25 | **95.8%** | 36.7% | **0.906** | **0.831** |
| **`dense` (`dense_cosine_sim`)** | `0.40` | 0.62 | 83.3% | 32.5% | 0.781 | 0.706 |
| **`dense` (`dense_cosine_sim`)** | `0.50` | 3.62 | 50.0% | 43.8% | 0.500 | 0.456 |
| **`dense` (`dense_cosine_sim`)** | `0.60` | 4.88 | 4.2% | 12.5% | 0.125 | 0.042 |
| **`hybrid_rrf_rerank` (`rerank_prob`)** | `0.30` | 1.00 | **87.5%** | **50.0%** | **0.844** | **0.739** |
| **`hybrid_rrf_rerank` (`rerank_prob`)** | `0.40` | 1.12 | 83.3% | 37.5% | 0.719 | 0.697 |
| **`hybrid_rrf_rerank` (`rerank_prob`)** | `0.50` | 1.38 | 83.3% | 39.2% | 0.719 | 0.697 |
| **`hybrid_rrf_rerank` (`rerank_prob`)** | `0.60` | 1.75 | 83.3% | 40.2% | 0.719 | 0.685 |

### Sweep D — Hybrid Alpha Weights ($\alpha \cdot S_{\text{dense}} + (1 - \alpha) \cdot S_{\text{BM25}}$)

| Weights ($\alpha$ Dense, $1-\alpha$ BM25) | Recall@5 | Precision@5 | MRR | nDCG@5 | Avg Total (ms) |
| :---: | :---: | :---: | :---: | :---: | :---: |
| **(0.2, 0.8)** | 95.8% | 37.5% | 0.648 | 0.687 | 11.02 |
| **(0.4, 0.6)** | 95.8% | 37.5% | 0.804 | 0.817 | 11.43 |
| **(0.5, 0.5)** | 95.8% | **40.0%** | 0.825 | **0.850** | 10.94 |
| **(0.6, 0.4)** | 95.8% | 37.5% | 0.828 | 0.835 | 10.19 |
| **(0.8, 0.2)** | 95.8% | 37.5% | **0.896** | 0.844 | **9.46** |

### Sweep E — Reranker Candidate Depth (`hybrid_rrf_rerank`)

| Candidate Pool → Rerank Top-K | Recall@K | Precision@K | MRR | nDCG@K | Avg Ret (ms) | Avg Rerank (ms) | Avg Total (ms) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **5 → 3** | 91.7% | **58.3%** | 0.844 | 0.825 | 10.93 | **314.83** | **325.81** |
| **10 → 5** | 95.8% | 40.0% | 0.844 | 0.822 | 11.41 | 606.55 | 618.02 |
| **15 → 5** | **100.0%** | 42.5% | **0.938** | 0.918 | 11.89 | 937.57 | 949.52 |
| **20 → 8** | **100.0%** | 28.1% | **0.938** | **0.928** | 11.37 | 1076.03 | 1087.47 |

### Recommended Optimal Configuration
- **Highest Accuracy / Clinical Safety:** `mode="hybrid_rrf_rerank"`, `chunking_strategy="contextual"`, `dense_top_k=15`, `bm25_top_k=15`, `rerank_top_k=5`, `final_top_k=5`, `rrf_k=60` → **100.0% Recall@5**, **0.938 MRR**, **0.918 nDCG@5** under 1s (`949.52 ms`), with `min_relevance_threshold=0.30` for high-precision noise filtering (`50.0%` Precision@5) and automatic abstention when `0` chunks pass.
- **Lowest Latency (< 10 ms):** `mode="hybrid_weighted"` (`dense_weight=0.5`, `bm25_weight=0.5`, `final_top_k=5`) → **95.8% Recall@5**, **0.850 nDCG@5** in **7.36 ms**.

---

## 📊 Day 6 RAG Evaluation Framework (RAGAS + Retrieval + Abstention)

Evaluates the full pipeline against [`evaluation/evaluation_dataset.json`](evaluation/evaluation_dataset.json) (**18 clinical questions**: 12 answerable across `numerical`, `direct_fact`, `multi_fact_single_report`, `multi_doc_comparison` + 6 abstention traps across `missing_info` and `unsupported_conclusion`) using **RAGAS 0.4.4** (Groq + local `all-MiniLM-L6-v2` embeddings, zero OpenAI keys) and deterministic grounding checks:

```bash
python evaluation/run_evaluation.py
# Or fast offline/deterministic mode without RAGAS LLM judge calls:
python evaluation/run_evaluation.py --no-ragas
```

### Part 1 — Retrieval-Only Configuration Comparison (18-Question Suite, `contextual` chunks)

| Configuration | Recall@5 | Precision@5 | MRR | nDCG@5 | Context Precision | Avg Ret (ms) | Avg Rerank (ms) | Avg Total (ms) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Dense`** | 88.9% | 33.3% | 0.769 | 0.780 | 80.9% | 15.88 | 0.00 | 15.93 |
| **`BM25`** | 93.5% | 34.4% | 0.609 | 0.720 | 72.6% | **0.09** | 0.00 | **0.11** |
| **`Hybrid (Weighted)`** | **100.0%** | 36.7% | **0.773** | 0.846 | **88.8%** | 11.99 | 0.00 | 12.04 |
| **`Hybrid + RRF`** | 91.7% | 36.7% | 0.755 | 0.822 | 87.1% | 12.54 | 0.00 | 12.59 |
| **`Hybrid + RRF + Reranker`** | **100.0%** | **40.0%** | 0.764 | **0.867** | 85.2% | 17.56 | 927.35 | 944.99 |

### Part 2 — End-to-End Pipeline & RAGAS Summary (`hybrid_rrf_rerank`, `top_k=5`)

| Metric | Observed Score | Notes |
| :--- | :---: | :--- |
| **Overall Pass Rate** | **100.0%** (18 / 18) | 12/12 answerable + 6/6 abstention |
| **Answerable Accuracy** | **100.0%** | `avg_fact_correctness = 0.9815` |
| **Abstention Accuracy** | **100.0%** | Zero hallucination on missing-info & unsupported-diagnosis traps |
| **Recall@5 / Context Recall** | **1.000** | All required clinical facts retrieved in top-5 |
| **Mean MRR / nDCG@5** | **0.764 / 0.867** | Strong top-rank clinical evidence placement |
| **Faithfulness** | **1.000** | RAGAS scored `1/18` (`1.000`) + deterministic claim-grounding fallback under Groq 8K TPM |
| **Answer Relevancy** | **0.710** | RAGAS scored `6/18` (`0.7271`); note abstention replies naturally have lower question cosine overlap (`0.249` on `missing_info`) |
| **Context Precision** | **0.825** | RAGAS scored `1/18` (`0.500`) + rank-weighted AP fallback |
| **Average Latency** | **1656.0 ms** | `19.6 ms` retrieval + `850.3 ms` rerank + `786.1 ms` Groq LLM |

### Part 3 — Breakdown by Clinical Category

| Category | Count | Pass Rate | Recall@5 | MRR | Faithfulness | Answer Relevancy | Fact Correctness |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`numerical`** | 4 | **100.0%** | 1.000 | 0.875 | 1.000 | 0.838 | 1.000 |
| **`direct_fact`** | 2 | **100.0%** | 1.000 | 1.000 | 1.000 | 0.725 | 1.000 |
| **`multi_fact_single_report`** | 3 | **100.0%** | 1.000 | 0.833 | 1.000 | 0.838 | 1.000 |
| **`multi_doc_comparison`** | 3 | **100.0%** | 1.000 | 0.417 | 1.000 | 0.894 | 0.889 |
| **`missing_info`** *(Abstain)* | 4 | **100.0%** | 1.000 | 0.750 | 1.000 | 0.249 | 1.000 |
| **`unsupported_conclusion`** *(Abstain)* | 2 | **100.0%** | 1.000 | 0.750 | 1.000 | 0.891 | 1.000 |

All results are exported to [`evaluation/evaluation_results.json`](evaluation/evaluation_results.json) and can be explored interactively in the **"📊 Evaluation Dashboard"** tab of `streamlit_app.py`.

---

## ⚡ Day 7 Production-Ready RAG Benchmarks

Run the production benchmark suite covering cache guardrails, batch ingestion throughput, cache latency comparison, FastAPI concurrent load tests, and PHI-safe log verification:

```bash
python benchmark_day7.py
python evaluation/run_evaluation.py --no-ragas --cache
```

### 1. Semantic Cache vs. Exact-Match vs. No Cache (12 Clinical Queries)

Suite composition: `4` unique queries + `4` exact repeats + `4` natural clinical paraphrases (`contextual` chunks, `hybrid_rrf_rerank`, `top_k=3`, `qwen/qwen3.8-27b`, with `55s` TPM cooldowns between modes):

| Caching Strategy | Avg Latency (ms) | P50 Latency (ms) | P95 Latency (ms) | Cache Hit Rate | Error Rate |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **No Cache** | 805.35 | 712.97 | 1110.09 | 0.0% | 0.0% |
| **Exact-Match Cache** | 478.21 | 697.93 | 748.76 | 33.3% | 0.0% |
| **Semantic Cache (`0.90`)** | **241.28** | **7.26** | **738.53** | **66.7%** | **0.0%** |

- **Speedup:** Semantic Caching cut mean end-to-end latency by **70.0%** (`805.35 ms` → `241.28 ms`, **3.34x** faster) and reduced median (P50) latency by **99.0%** (`712.97 ms` → `7.26 ms`, **98.2x** faster) across exact and paraphrased queries.
- **Safety & Isolation Checks (`all_passed: True`):**
  - Same-patient paraphrase hit (`SYN-001` HbA1c, similarity `0.90715`): **Allowed**
  - Cross-patient leakage (`SYN-001` cached → `SYN-002` / `SYN-003` queried): **Blocked**
  - Mutated/stale `corpus_fingerprint` lookup: **Blocked**
  - PHI observability audit across `55` events in `logs/rag_events.jsonl`: **Zero raw queries, PHI tokens, or API keys logged** (`rolling P95 = 848.85 ms`).

### 2. Concurrent Async FastAPI Load Test & Batch Ingestion

- **Batch Ingestion (`BatchDocumentProcessor`, `batch_size=32`, `max_workers=4`):** Processed `3` valid files (`51` fixed chunks) at **1.77 docs/sec** (**30.11 chunks/sec**, `1694.03 ms` total) while gracefully skipping `1` corrupted `.pdf` file (`files_failed: 1`) without aborting the batch.
- **Validation Guardrails:** `GET /health` returned `200`, while empty queries, invalid retrieval modes, and out-of-bounds `top_k=999` cleanly returned `HTTP 422`.

| FastAPI Concurrency (`POST /query`) | Throughput (req/s) | Avg Latency (ms) | P95 Latency (ms) | Cache Hit Rate | Error Rate |
| :---: | :---: | :---: | :---: | :---: | :---: |
| **5 Concurrent Async Requests** | **92.25** | **47.86** | **52.71** | 100.0% | 0.0% |
| **10 Concurrent Async Requests** | **67.50** | **125.38** | **141.04** | 100.0% | 0.0% |

### 3. Day 6 Baseline Regression Verification (`--cache` Enabled)

Re-running the 18-question clinical & abstention benchmark (`evaluation/run_evaluation.py --no-ragas --cache`) confirmed zero regression in retrieval or clinical groundedness:

| Metric | Day 6 Baseline (No Cache) | Day 7 (`--cache` Enabled) |
| :--- | :---: | :---: |
| **Overall Pass Rate** | **100.0%** (18 / 18) | **100.0%** (18 / 18) |
| **Answerable / Abstention Accuracy** | **100.0% / 100.0%** | **100.0% / 100.0%** |
| **Recall@5 / MRR / nDCG@5** | `1.000 / 0.764 / 0.867` | `1.000 / 0.764 / 0.867` |
| **Faithfulness / Context Recall** | `1.000 / 1.000` | `1.000 / 1.000` |

---

## 🧭 Day 8 Adaptive RAG, Query Routing & Corrective RAG (CRAG)

Enable `adaptive_rag=True` on `RAGPipeline.run_with_details(...)` (or toggle **"🧭 Enable Adaptive / Corrective RAG"** in the `streamlit_app.py` sidebar) to dynamically route queries, verify evidence sufficiency on calibrated `[0, 1]` scores + entity completeness + documentation-gap detection, trigger at most 1 corrective rewrite retry (`max_retries=1`), and safely abstain on missing records.

```mermaid
flowchart TD
    Q(["Incoming Query"]) --> QR["QueryRouter (Safety Rules + LLM Fallback)"]
    QR -->|general| GEN["Bypass Vector/BM25 Retrieval"]
    GEN --> GLLM["Concise General-Knowledge LLM Answer"]
    QR -->|medical_record| MED["Hybrid + RRF + Reranker"]
    QR -->|multi_hop| MH["Multi-Query + Expanded Pool + RRF + Reranker"]
    QR -->|unknown| UNK["Safe Hybrid + RRF + Reranker"]
    MED --> EVAL["RetrievalEvaluator (Calibrated Scores + Entities + Doc-Gaps)"]
    MH --> EVAL
    UNK --> EVAL
    EVAL -->|correct| ANS["Grounded LLM Generation (Real Chunks Only)"]
    EVAL -->|"ambiguous / incorrect (retry 1/1)"| RW["QueryRewriter + Broadened Retrieval"]
    RW --> REVAL["Re-Evaluate Evidence (max_retries = 1)"]
    REVAL -->|"correct / grounded"| ANS
    REVAL -->|"incorrect / undocumented"| ABS["Explicit Abstention (No Hallucination)"]
```

Run the Day 8 benchmark suite (`6` roadmap cases + `3` clinical layman, 3-patient multi-hop, and out-of-domain edge cases):

```bash
python benchmark_day8.py
```

### Observed Day 8 Results (`synthetic_medical_reports.md`, `contextual` chunks, `qwen/qwen3.8-27b`)

| ID | Query | Route | Strategy | Initial Eval | Retry (`<=1`) | Final Eval | Abstain | Total (ms) | Result |
| :--- | :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **D8-01** | What is SYN-001's HbA1c? | `medical_record` | `hybrid_rrf_rerank_crag` | `correct` | `False` | `correct` | `False` | 1844.7 | **PASS** (`6.0%`) |
| **D8-02** | What is SYN-002's LVEF? | `medical_record` | `hybrid_rrf_rerank_crag` | `correct` | `False` | `correct` | `False` | 1019.2 | **PASS** (`58%`) |
| **D8-03** | Compare SYN-001 and SYN-002's relevant measurements | `multi_hop` | `multi_query_hybrid_rrf_rerank_crag` | `correct` | `False` | `correct` | `False` | 1987.2 | **PASS** (both covered) |
| **D8-04** | What is RAG? | `general` | `bypass_general_llm` | `skipped` | `False` | `skipped` | `False` | 672.9 | **PASS** (retrieval skipped) |
| **D8-05** | What was SYN-002's angiography result? | `medical_record` | `hybrid_rrf_rerank_crag` | `ambiguous` | `True` | `incorrect` | `True` | 1839.9 | **PASS** (clean abstain) |
| **D8-06** | What is SYN-003's smoking history? | `medical_record` | `hybrid_rrf_rerank_crag` | `ambiguous` | `True` | `incorrect` | `True` | 2012.5 | **PASS** (not documented) |
| **D8-07** | What is the heart pumping percentage of SYN-002? | `medical_record` | `hybrid_rrf_rerank_crag` | `ambiguous` | `True` | `correct` | `False` | 2348.8 | **PASS** (rescued `58%`) |
| **D8-08** | Compare oxygen saturation across SYN-001, SYN-002, and SYN-003 | `multi_hop` | `multi_query_hybrid_rrf_rerank_crag` | `correct` | `False` | `correct` | `False` | 4817.0 | **PASS** (`98%`, `97%`, `94%`) |
| **D8-09** | Blorp zindle xq99? | `unknown` | `safe_hybrid_rrf_rerank_crag` | `incorrect` | `True` | `incorrect` | `True` | 2002.2 | **PASS** (safe abstain) |

- **Roadmap 6/6 Pass Rate:** **100.0%** (`6 / 6`) · **Overall Pass Rate:** **100.0%** (`9 / 9`) · **Loop Cap (`retry_count <= 1`):** **100%** enforced.
- Full execution, routing, evaluation, retry, and latency traces are archived in [`scratch/benchmark_day8_results.json`](scratch/benchmark_day8_results.json).

---

## 🕸️ Day 9 GraphRAG & Medical Knowledge Graph (Neo4j + Hybrid Fusion)

Enable `use_graph_rag=True` on `RAGPipeline.run_with_details(...)` (or toggle **"🕸️ Enable GraphRAG (Neo4j / Snapshot)"** in `streamlit_app.py`) to fuse structured patient knowledge graph traversals with Hybrid Vector + BM25 + Cross-Encoder passages.

```mermaid
flowchart LR
    P["Patient (SYN-001..003)"] -->|HAS_REPORT| R["Report (3)"]
    R -->|CONTAINS_TEST| T["Test (44 Labs & Vitals)"]
    R -->|HAS_FINDING| F["Finding (15 Verified)"]
    R -->|IDENTIFIES| O["Organism (1)"]
    P -->|TAKES| M["Medication (3)"]
```

Populate Neo4j / refresh the offline JSON snapshot (`scratch/medical_graph_snapshot.json`) and run the 8-case GraphRAG benchmark (`qwen/qwen3.8-27b`, `contextual` chunks, `hybrid_rrf_rerank`):

```bash
python benchmark_day9.py
```

### Knowledge Graph Schema & Grounding Audit (`synthetic_medical_reports.md`)

- **Nodes:** `Patient` (`3`) · `Report` (`3`) · `Test` (`44`) · `Finding` (`15`) · `Organism` (`1`) · `Medication` (`3`) · **Total Relationships:** `66`
- **Strict Grounding Checks (`all_passed: True`):** Zero unverified diabetes diagnosis findings on `SYN-001`, zero coronary angiography nodes on `SYN-002`, zero smoking nodes on `SYN-003`, and zero medications attributed to `SYN-001`.
- **Resilience Mode:** Automatically syncs with Neo4j Aura (`MERGE`) when `NEO4J_URI`/`NEO4J_PASSWORD` are configured in `.env`, and falls back seamlessly to `scratch/medical_graph_snapshot.json` when Neo4j is unconfigured or offline.

### Observed Day 9 GraphRAG Benchmark Results

| ID | Category | Query | Backend | Graph Facts | Graph (ms) | Total (ms) | Result |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **D9-01** | `single_entity_test` | What is SYN-002's ejection fraction? | `json_snapshot` | 1 | 1.47 | 2467.9 | **PASS** (`58%`) |
| **D9-02** | `ranking_highest` | Which patient has the highest HbA1c? | `json_snapshot` | 2 | 0.24 | 1358.6 | **PASS** (`SYN-001`, `6.0%`) |
| **D9-03** | `multi_hop_comparison` | Compare SYN-001 and SYN-002's relevant measurements | `json_snapshot` | 19 | 0.23 | 1732.8 | **PASS** (both covered) |
| **D9-04** | `relationship_organism` | Which organism was isolated from SYN-003's sputum culture? | `json_snapshot` | 1 | 0.13 | 1077.2 | **PASS** (`Haemophilus influenzae`) |
| **D9-05** | `relationship_medication` | What medications are documented for SYN-002 and SYN-003? | `json_snapshot` | 3 | 0.19 | 1266.3 | **PASS** (`Atorvastatin`, `Amoxicillin-clavulanate`, `Paracetamol`) |
| **D9-06** | `ranking_lowest` | Which patient has the lowest oxygen saturation? | `json_snapshot` | 4 | 0.18 | 3138.2 | **PASS** (`SYN-003`, `94%`) |
| **D9-07** | `unverified_trap` | Does SYN-001 have confirmed diabetes? | `json_snapshot` | 1 | 0.11 | 8258.6 | **PASS** (does not establish) |
| **D9-08** | `missing_test_trap` | What was SYN-002's coronary angiography result? | `json_snapshot` | 1 | 0.19 | 9057.4 | **PASS** (safe abstain) |

- **Overall GraphRAG Pass Rate:** **100.0%** (`8 / 8`) · Full traces archived in [`scratch/benchmark_day9_results.json`](scratch/benchmark_day9_results.json).

---

## 🤖 Day 10 Agentic RAG & Tool Calling

Enable `agentic_rag=True` (`agent_mode="rule"` or `"llm_tool_calling"`) on `RAGPipeline.run_with_details(...)` (or toggle **"🤖 Enable Agentic RAG (Tool Calling)"** in the `streamlit_app.py` sidebar) to let `MedicalRAGAgent` dynamically select and validate retrieval/graph tools with strict `max_retries=1` and `max_tool_calls=2` loop guards.

```mermaid
flowchart TD
    Q(["Clinician Query"]) --> DEC["DecisionEngine (Rule-Based or Groq LLM Tool Caller)"]
    DEC -->|direct_answer| GEN["General Non-Medical Answer (0 Tool Calls)"]
    DEC -->|"validate schema & patient_id"| REG["ToolRegistry (vector / bm25 / hybrid / graph)"]
    REG --> EVAL["RetrievalEvaluator (Calibrated Score + Entities + Doc-Gaps)"]
    EVAL -->|correct| ANS["Grounded LLM Answer (Sources + Citations)"]
    EVAL -->|"ambiguous / incorrect (calls < 2)"| RW["Rewrite Query + Hybrid Retry (1/1 Max)"]
    RW --> REVAL["Re-Evaluate Evidence"]
    REVAL -->|correct| ANS
    REVAL -->|"incorrect / undocumented"| ABS["Safe Abstention (Zero Hallucination)"]
```

Run the 3-way comparison across Traditional RAG vs. Agentic RAG (`rule`) vs. Agentic RAG (`llm_tool_calling`):

```bash
python benchmark_day10.py
```

### Observed Day 10 Comparison (`8` Clinical & Tool-Routing Queries, `contextual` chunks, `qwen/qwen3.8-27b`)

| Architecture | Answer Accuracy | Faithfulness | Tool Selection Acc | Retrieval Success | Abstention Accuracy | Avg Latency (ms) | Tool Calls / Query |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Traditional Hybrid RAG (Fixed)** | 75.0% | 0.875 | N/A (Fixed) | 87.5% | 75.0% | 2462.6 | 1.00 |
| **Agentic RAG (Rule-Based)** | **100.0%** | **1.000** | **100.0%** | **100.0%** | **100.0%** | **585.1** | 1.12 |
| **Agentic RAG (LLM Tool Calling)** | **100.0%** | **1.000** | **100.0%** | **100.0%** | **100.0%** | 6775.0 | 1.12 |

- **Why Agentic RAG Outperformed Fixed Traditional RAG:** Traditional RAG failed on cross-patient HbA1c ranking (`D10-04`) and unnecessarily searched clinical PDFs for `"What is RAG?"` (`D10-08`), whereas both **Rule-Based** and **LLM Tool Calling** agents achieved **100.0%** across Answer Accuracy, Tool Selection (`direct_answer` vs. `graph_search` vs. `hybrid_search`), Retrieval Success, and Abstention Accuracy (`SYN-002` angiography & `SYN-003` smoking history), with **Rule-Based Agentic RAG** running **4.2x faster** (`585.1 ms` vs. `2462.6 ms`).
- **Schema & Resilience Checks (`all_passed: True`):** Verified unknown tool rejection, bad `patient_id` / `top_k` validation errors, automatic fallback on malformed LLM JSON or unregistered tool output, and hard clinical safety overrides blocking `direct_answer` for clinical queries. Full traces are archived in [`scratch/benchmark_day10_results.json`](scratch/benchmark_day10_results.json).

---

## 🧩 Day 11 Multi-Agent Systems & LangGraph Orchestration

Enable `multi_agent_rag=True` on `RAGPipeline.run_with_details(...)` (or toggle **"🧩 Enable Multi-Agent LangGraph"** in the `streamlit_app.py` sidebar) to orchestrate a deterministic `StateGraph(MedicalAgentState)` with strict patient isolation and zero-loop bounds (`max_steps=4`).

```mermaid
flowchart LR
    S(["SupervisorAgent\n(Authorize patient_ids & task_type)"]) --> RET["Retrieval Agent\n(Scoped Day 10 Tools + RetrievalEvaluator)"]
    RET -->|"Supervisor Edge"| ANA["Analysis Agent\n(GroqLLM Synthesis or 0-Call Short-Circuit)"]
    ANA -->|"Supervisor Edge"| RSP["Response Agent\n(Final Check or Controlled Abstention)"]
    RSP --> END_N(["END"])
```

Compare **Day 10 Single-Agent RAG** vs. **Day 11 Multi-Agent LangGraph RAG** across the 5 clinical evaluation tasks:

```bash
python benchmark_day11.py
```

### Observed Day 10 vs. Day 11 Comparison (`5` Roadmap Questions, `contextual` chunks, `qwen/qwen3.8-27b`)

| Architecture | Answer Acc | Faithfulness | Routing Acc | Avg Time (ms) | LLM Calls / Q | Avg Tokens / Q | Failure Rate | Traceability | Patient Isolation |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Day 10 Single-Agent RAG (Rule)** | **100.0%** | **1.000** | **100.0%** | **765.2** | 0.80 | **716.2** | **0.0%** | **100.0%** | **100.0%** |
| **Day 11 Multi-Agent LangGraph RAG** | **100.0%** | **1.000** | **100.0%** | 2242.1 | 0.80 | 1536.2 | **0.0%** | **100.0%** | **100.0%** |

- **Zero Hallucination & Clean Short-Circuit:** On `SYN-002`'s undocumented coronary angiography query (`D11-04`), `Retrieval Agent` flagged insufficient evidence (`evidence_sufficient=False`), causing `Analysis Agent` to short-circuit cleanly with `0` LLM calls and `0` tokens (`201.2 ms`), and `Response Agent` emitted `"Insufficient evidence found to answer this question."`.
- **Per-Patient Multi-Document Isolation (`100.0%`):** Both single-patient (`SYN-001`, `SYN-002`, `SYN-003`) and multi-patient comparison (`SYN-001` & `SYN-002` findings) queries strictly retrieved chunks matching authorized `patient_ids` with zero cross-patient leakage (`SYN-003` excluded). Full step traces are archived in [`scratch/benchmark_day11_results.json`](scratch/benchmark_day11_results.json).

---

## 🧠 Day 12 Agent Memory, LangGraph Checkpointing & Human-in-the-Loop Review

Enable `thread_id`, `authorized_patient_ids`, and `require_human_review=True` on `RAGPipeline.run_with_details(...)` (or via **"🧩 Multi-Agent LangGraph & Memory/HITL (Days 11–12)"** in `streamlit_app.py`, or `POST /query` + `POST /review` in FastAPI) to support persistent multi-turn clinical follow-ups, isolated session threads, and clinician approval before export.

```mermaid
flowchart LR
    MEM["ThreadConversationMemory\n(Coreference + Patient ACL)"] --> SUP["SupervisorAgent"]
    SUP --> RET["Retrieval Agent"]
    RET --> ANA["Analysis Agent"]
    ANA --> RSP["Response Agent"]
    RSP -->|"require_human_review=True"| HITL["Human Review Agent\n(interrupt() -> pending)"]
    HITL -->|"Command(resume=approved)"| EXP["Exportable reviewed_summary"]
    HITL -->|"Command(resume=rejected)"| BLK["Export Blocked"]
```

Run all 6 Day 12 memory, isolation, checkpointing, HITL, security, and FastAPI verification checks:

```bash
python benchmark_day12.py
```

### Observed Day 12 Verification Results (`benchmark_day12.py`)

| Criterion | Status | Observed Verification Summary |
| :--- | :---: | :--- |
| **1. Context Retention (4-Turn Follow-up)** | **PASS** | `4 / 4` turns passed on `medical_session_001` (`SYN-001` HbA1c `6.0%` → elevated `> 5.6%` → glucose `112 mg/dL` → `6.0%` vs `112`) |
| **2. Session Isolation (`thread_id`)** | **PASS** | Zero `SYN-001` carryover or coreference leakage into `medical_session_002` |
| **3. Checkpointing & Recovery (`MemorySaver`)** | **PASS** | `8` messages persisted in `medical_session_001` checkpoint; paused `next=['human_review']` resumed cleanly |
| **4. HITL Approval & Rejection (`interrupt`)** | **PASS** | Unapproved `reviewed_summary` stayed empty (`""`); `approved` unlocked `242`-char export; `rejected` blocked export (`0` chars) |
| **5. Patient Access Restriction (Security)** | **PASS** | Unauthorized `SYN-002` & `SYN-003` queries blocked inside `authorized_patient_ids=['SYN-001']` (`0` chunks leaked) |
| **6. FastAPI `/query` + `/review` HITL** | **PASS** | `HTTP 200` `pending` pause on `/query` → `HTTP 200` `approved` export unlocked via `/review` |

- **Overall Day 12 Pass Rate:** **100.0%** (`6 / 6`) · Full traces archived in [`scratch/benchmark_day12_results.json`](scratch/benchmark_day12_results.json).

---

## ⚡ Day 13 Advanced LangGraph: Parallel Fan-Out Subgraphs, Conditional Routing & Fault Tolerance

Enable `parallel_graph=True` / `orchestration_mode="parallel"` on `RAGPipeline.run_with_details(...)` (or toggle **"⚡ Parallel Fan-Out Subgraph (Day 13)"** in `streamlit_app.py`) to run conditional query entry routing, concurrent Dense + BM25 + Graph retrieval workers with RRF + Cross-Encoder fan-in, shared `EvidenceValidationSubgraph` gating, fast abstention short-circuiting (`abstain_fast`), and bounded node/branch retries (`max_node_retries=1`, `max_branch_retries=1`).

```mermaid
flowchart TD
    Q(["SupervisorAgent\n(Authorize & Route)"]) -->|general_direct| GD["General Direct Agent\n(0 Retrieval Calls)"]
    Q -->|parallel_clinical| FAN["Parallel Retrieval Subgraph\n(Dense || BM25 || Graph Fan-Out -> RRF+Rerank Fan-In)"]
    Q -->|sequential_clinical| SEQ["Sequential Retrieval Agent"]
    FAN --> EV["Shared EvidenceValidationSubgraph\n(Calibrated Scores + Patient ACL + Doc-Gaps)"]
    SEQ --> EV
    EV -->|evidence_sufficient=True| ANA["Analysis Agent\n(Grounded GroqLLM)"]
    EV -->|evidence_sufficient=False| ABS["Fast Abstention Gate\n(0 LLM Analysis Calls)"]
    ANA --> RSP["Response Agent"]
    RSP -->|"require_human_review=True"| HITL["Human Review Agent (interrupt)"]
    GD -->|"require_human_review=True"| HITL
    RSP --> END_N(["END"])
    GD --> END_N
    ABS --> END_N
    HITL --> END_N
```

Run the Day 13 conditional routing, HITL compatibility, Sequential vs. Parallel benchmark, and simulated branch fault-tolerance suite:

```bash
python benchmark_day13.py
```

### 1. Conditional Routing & HITL Compatibility (`4 / 4` Routing + `2 / 2` HITL)

| Check ID | Query | Route Branch | Nodes Executed | LLM Calls | Total (ms) | Status |
| :--- | :--- | :--- | :--- | :---: | :---: | :---: |
| **R1_general** | What is RAG? | `general_direct` | `supervisor -> general_direct` | 1 | 176.6 | **PASS** (0 retrieval) |
| **R2_single_patient** | What is SYN-001's HbA1c? | `parallel_clinical` | `supervisor -> parallel_retrieve -> analyze -> respond` | 1 | 6687.6 | **PASS** (`6.0%`) |
| **R3_multi_hop** | Compare SYN-001 and SYN-002 findings. | `parallel_clinical` | `supervisor -> parallel_retrieve -> analyze -> respond` | 1 | 4866.5 | **PASS** (both covered) |
| **R4_abstain_fast** | What was SYN-002's angiography result? | `parallel_clinical` | `supervisor -> parallel_retrieve -> abstain_fast` | **0** | 1138.4 | **PASS** (fast abstain) |
| **HITL Checks** | `general_direct` & `parallel_clinical` | Both | `interrupt() -> pending` → `Command(resume=approved)` | — | — | **PASS (`2 / 2`)** |

### 2. Sequential (Day 11) vs. Parallel Fan-Out Subgraph (Day 13) (`5` Clinical Questions)

| Orchestration Mode | Answer Acc | Faithfulness | Avg Retrieval (ms) | Mean Fan-Out Wall (ms) | Avg Total (ms) | LLM Calls (Total) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Sequential Multi-Agent (Day 11)** | **100.0%** | **100.0%** | 343.13 | N/A | 14215.23 | 4 / 5 |
| **Parallel Fan-Out Subgraph (Day 13)** | **100.0%** | **100.0%** | 345.76 | **25.98** | **9187.07** (**1.55x faster**) | 4 / 5 |

- **Fast Abstention & Multi-Patient Comparison Highlights:** On undocumented angiography (`Q4`), `abstain_fast` bypassed LLM analysis (`0` LLM calls) and completed in **`201.61 ms`** (`234.80 ms` sequential). On multi-patient comparison (`Q5`), parallel retrieval reduced retrieval latency from `557.87 ms` to **`482.59 ms`** (`fanout_wall = 33.99 ms`).

### 3. Simulated Fault Tolerance (`RuntimeError` Injected in `Graph` Worker)

| Test ID | Query | Injected Fault | Attempts (`max_retries=1`) | Recovered Via | Accuracy | Status |
| :--- | :--- | :--- | :---: | :--- | :---: | :---: |
| **F1_single** | What is SYN-002's LVEF? | `RuntimeError` in `branch_graph` | 2 (`node_errors` logged) | `Dense` (`22.3 ms`) + `BM25` (`0.2 ms`) | **100%** (`58%`) | **PASS** |
| **F2_multi** | Compare SYN-001 and SYN-002 findings. | `RuntimeError` in `branch_graph` | 2 (`node_errors` logged) | `Dense` (`33.0 ms`) + `BM25` (`0.5 ms`) | **100%** (both patients) | **PASS** |

- **Overall Day 13 Verification (`all_suites_passed: True`):** Full step, branch-latency, and fault-isolation traces are archived in [`scratch/benchmark_day13_results.json`](scratch/benchmark_day13_results.json).

---

## 🤝 Day 14 Multi-Agent Communication, Contracts, Conflict Resolution & Partial-Failure Coordination

Every orchestration node (`SupervisorAgent`, `ParallelRetrievalSubgraph` workers, `EvidenceValidationSubgraph`, `RetrievalAgent`, `AnalysisAgent`, `ResponseAgent`, `HumanReviewAgent`, `GeneralDirectAgent`, and `AbstainFastNode`) now communicates via Pydantic v2 schema-validated `AgentMessageEnvelope` messages tracked in `CoordinationLedger`, audited by `ConflictResolver`, and exposed in `RAGPipeline`, FastAPI `/query`, and **Query Intelligence & Trace Debug** in `streamlit_app.py`.

```mermaid
flowchart LR
    NODES["LangGraph Nodes & Subgraphs"] -->|"emit AgentMessageEnvelope"| LED["CoordinationLedger\n(Schema, Confidence [0,1], Patient ACL)"]
    LED -->|violation| VIOL["Log contract_violations\n(No Silent Mutation)"]
    LED -->|validated evidence| CR["ConflictResolver\n(Patient+Metric Extraction)"]
    CR -->|"mismatch (e.g. KG vs Lab Report)"| FLAG["Prefer Cited Report\nDowngrade Conf -> Auto-HITL (interrupt)"]
    CR -->|"node_errors + healthy branches"| DEG["coordination_status = degraded_partial"]
    CR -->|"clean consensus"| OK["coordination_status = complete"]
```

### Schema Contract (`AgentMessageEnvelope`)

- **Required Typed Fields:** `agent_name`, `task_id`, `status` (`"ok"` | `"partial"` | `"failed"` | `"abstained"`), `result`, `evidence` (`document_id`, `patient_id`, `section`, `relevance_score`, `source_type`), `errors`, bounded finite `confidence` in `[0.0, 1.0]`, `timestamp_ms`, and `correlation_id`.
- **Conflict Resolution Precedence:** Structured cited lab/clinical report passages rank above Knowledge Graph relationship triples (`3 > 2 > 1 > 0`). Unresolved numeric/dose discrepancies flag `conflicts_detected`, reduce confidence (`conflict_flagged`), warn the clinician transparently, and auto-escalate to LangGraph `interrupt()` human review without inventing diagnoses or tests.

Run the Day 14 verification suite:

```bash
python benchmark_day14.py
```

### Observed Day 14 Verification Results (`benchmark_day14.py`)

| Suite / Check | Status | Coordination Status | Observed Details |
| :--- | :---: | :---: | :--- |
| **1. Contract Validation (`CoordinationLedger`)** | **PASS** | `complete` / `violations=3` | Valid envelope kept (`1`); missing fields, `confidence=1.45`/`-0.1`, and `SYN-002` leak inside `["SYN-001"]` rejected |
| **2. Conflict Detection & HITL Escalation** | **PASS** | `conflict_flagged` | `0` clean-corpus false positives; injected KG `7.4%` vs. Report `6.0%` HbA1c flagged → preferred `6 %`, `conf=0.05`, auto-HITL `pending -> approved` |
| **3. Partial-Failure Coordination** | **PASS** | `degraded_partial` | Injected `RuntimeError` in `ParallelWorker::graph` (`status="failed"`); `Dense`+`BM25` (`ok`) delivered isolated `SYN-001` vs. `SYN-002` comparison (`8` envelopes, `conf=0.10`) |
| **4. E2E `E1_single` (`SYN-001` HbA1c)** | **PASS** | `complete` | `8` valid envelopes, `0` violations, `conf=0.5085`, `16248.4 ms` (`6.0%`) |
| **4. E2E `E2_compare` (`SYN-001` vs `SYN-002`)** | **PASS** | `complete` | `8` valid envelopes, `0` violations, `conf=0.4494`, `24159.3 ms` |
| **4. E2E `E3_abstain` (`SYN-002` angiography)** | **PASS** | `abstained` | `7` valid envelopes, `0` violations, `0` LLM calls, `279.8 ms` |
| **4. Checkpointed HITL (`SYN-002` LVEF)** | **PASS** | `complete` | Paused via `interrupt()` (`pending`) → `Command(resume="approved")` unlocked `58%` export |
| **4. FastAPI `POST /query` Parity** | **PASS** | `complete` | `HTTP 200`, `8` envelopes, `0` violations, `conf=0.5085`, answer contains `6.0%` |

- **Overall Day 14 Verification (`all_suites_passed: True`):** Full JSON trace archived in [`scratch/benchmark_day14_results.json`](scratch/benchmark_day14_results.json).

---

## 🔌 Day 15 Model Context Protocol (MCP) Server & Client Integration

Expose read-only, ACL-scoped Medical RAG tools over standard MCP `stdio` transport (`Medical-RAG-Tools` via `mcp>=1.2.0` / `FastMCP` + `MCPServer`) without modifying Day 1–14 workflows, checkpointing, or HITL gates, and optionally inspect discovered tools & audit logs in the **🔌 Developer MCP Inspector (Day 15)** sidebar expander in `streamlit_app.py` (off by default in clinical mode).

### MCP Tools & Read-Only Security Boundaries (`app/mcp/medical_mcp_server.py`)

| Tool Name | Underlying Wrappers | Read-Only (`readOnlyHint`) | Input Validation & Access Control |
| :--- | :--- | :---: | :--- |
| **`search_medical_reports`** | `validate_query` + `hybrid_search_tool` + `_filter_by_patient_id` + `EvidenceValidationSubgraph` | `True` | Rejects empty / `>1000`-char queries & invalid `top_k` (`[1, 20]`); enforces `authorized_patient_ids` ACL on query entities & chunks; abstains cleanly on missing evidence |
| **`get_report_details`** | `GraphRetriever.get_snapshot()` + `_query_findings` / `_query_organisms` / `_query_medications` | `True` | Strict `^SYN-\d{3}$` `report_id` regex (`INVALID_REPORT_ID` rejects Cypher/path-traversal payloads) + `authorized_patient_ids` ACL (`UNAUTHORIZED_PATIENT_ACCESS`) |
| **`get_report_test_results`** | `GraphRetriever._query_tests` (parameterized Cypher / verified JSON snapshot) | `True` | Strict `^SYN-\d{3}$` `report_id` validation + `authorized_patient_ids` ACL; never exposes Neo4j credentials, Groq API keys, or raw Cypher/SQL execution |

Run the live `stdio` MCP client + server verification harness:

```bash
python benchmark_day15_mcp.py
```

### Observed Day 15 MCP Verification Results (`benchmark_day15_mcp.py`)

| Suite / Check | Status | MCP Output / Error Code | Observed Details |
| :--- | :---: | :--- | :--- |
| **1. Tool Discovery (`list_tools`)** | **PASS** | `3` tools advertised | `search_medical_reports`, `get_report_details`, `get_report_test_results` (`all_schemas_valid: True`, `2.67 ms`) |
| **2. `M2-01` `SYN-001` HbA1c** | **PASS** | `status="ok"` | Returned cited `SYN-001` chunks containing `6.0%` (`evidence_sufficient: True`, `0` cross-patient leaks) |
| **2. `M2-02` `SYN-003` Sputum Organism** | **PASS** | `status="ok"` | Returned `SYN-003` chunks identifying `Haemophilus influenzae` (`658.38 ms` warm) |
| **2. `M2-03` `SYN-002` Report Details** | **PASS** | `status="ok"` | Returned `7` verified findings (Sinus rhythm ECG, `58%` LVEF) + `Atorvastatin 10 mg` (`1.58 ms`) |
| **2. `M2-04` `SYN-001` Structured Labs** | **PASS** | `status="ok"` | Returned `18` structured tests (`HbA1c = 6.0%`, `Fasting plasma glucose = 112 mg/dL`, `0.13 ms`) |
| **3. `M3-01` `SYN-002` Angiography Gap** | **PASS** | `status="abstained"` | `undocumented_topic_detected: True`, `results: []` (zero fabrication) |
| **3. `M3-02` `SYN-003` Smoking History** | **PASS** | `status="abstained"` | `undocumented_topic_detected: True`, `results: []` |
| **4. `M4-01..03` Unauthorized Patient ACL** | **PASS** | `UNAUTHORIZED_PATIENT_ACCESS` | Blocked `SYN-002`/`SYN-003` across all 3 tools when `authorized_patient_ids=["SYN-001"]` |
| **4. `M4-04..05` Input Injection & Bounds** | **PASS** | `INVALID_REPORT_ID` / `QUERY_TOO_LONG` | Rejected `"MATCH (n) DETACH DELETE n"` and oversized query; `0` credential strings exposed (`12` audit events) |

- **Overall Day 15 Verification (`all_suites_passed: True`):** Full `stdio` discovery, tool response, and audit traces are archived in [`scratch/benchmark_day15_mcp_results.json`](scratch/benchmark_day15_mcp_results.json).

---

## 🧾 Day 16 Structured Outputs, Repair Retries & Deterministic Clinical Fallback

Every clinical Multi-Agent workflow turn (and FastAPI `POST /query` response) now produces a strict Pydantic v2 `StructuredMedicalResponse` (`app/schemas/clinical_output.py`) validated and repaired by `parse_and_validate_clinical_output(...)` (`app/orchestration/structured_output.py`), surfaced alongside `final_answer` in `RAGPipeline.run_with_details` and **Query Intelligence & Trace Debug** in `streamlit_app.py`.

```mermaid
flowchart LR
    EV["Validated Clinical Evidence + Conflicts"] -->|insufficient / gap / denied| ABS["Short-Circuit Abstention\n(status=abstained, findings=[], 0 LLM calls)"]
    EV -->|sufficient| LLM["GroqLLM Structured JSON Generation"]
    LLM -->|clean JSON / fence / prose| VAL{"Pydantic v2 + Patient ACL Check\n(extra='forbid', conf [0,1])"}
    VAL -->|valid| OK["parse_mode = llm_structured"]
    VAL -->|"invalid (attempts <= 2)"| REP["Targeted LLM Repair Retry\n(Exact Validation Errors)"]
    REP --> VAL
    VAL -->|"retries exhausted / LLM offline"| FB["Deterministic Grounded Fallback\n(parse_mode=deterministic_fallback)"]
```

### Schema Contract (`app/schemas/clinical_output.py`)

- **`CitationRecord` (`extra="forbid"`):** `report_id`, `section`, `source_type` (`"dense"` | `"bm25"` | `"hybrid"` | `"graph"` | `"report"`), `excerpt_hash`.
- **`ClinicalFinding` (`extra="forbid"`):** `metric_or_topic`, `value`, `unit`, `patient_id`, `status` (`"supported"` | `"conflicted"` | `"unverified"`), finite bounded `confidence` in `[0.0, 1.0]`.
- **`StructuredMedicalResponse` (`extra="forbid"`):** `status` (`"ok"` | `"abstained"` | `"conflict_flagged"` | `"access_denied"`), `patient_ids`, `summary`, `findings` (strictly `[]` when abstained or access-denied), `citations`, `missing_evidence`, `conflicts`, `confidence` `[0.0, 1.0]`, `requires_human_review`, `disclaimer`, `parse_mode`, and bounded `repair_attempts` (`0..2`).

Run the Day 16 verification suite:

```bash
python benchmark_day16_medical.py
```

### Observed Day 16 Verification Results (`benchmark_day16_medical.py`)

| Suite / Check | Status | `parse_mode` | Repairs | Observed Details |
| :--- | :---: | :--- | :---: | :--- |
| **1. `SYN-001` HbA1c (Live LLM)** | **PASS** | `llm_structured` | `0` | Valid `StructuredMedicalResponse`, `status="ok"`, `conf=0.98`, `1` finding, `3` citations |
| **1. `SYN-001` vs. `SYN-002` (Live Multi)** | **PASS** | `deterministic_fallback` | `2` | Auto-recovered after schema validation retries; covered `['SYN-001', 'SYN-002']` with `0` leaks |
| **2. Malformed JSON Repair** | **PASS** | `repaired_json` | `1` | Caught `json_parse_error` (`1`) and repaired fenced JSON cleanly on attempt `1` |
| **2. Multi-Error Schema Repair** | **PASS** | `repaired_json` | `2` | Caught `confidence=1.8` + missing `citations` (`3` errors) and repaired cleanly on attempt `2` |
| **3. Exhausted-Retry Fallback** | **PASS** | `deterministic_fallback` | `2` | Extracted `9` grounded findings (`HbA1c=6.0%`) after `2` failed repairs with zero crash |
| **3. Offline Unreachable LLM** | **PASS** | `deterministic_fallback` | `0` | `pipeline.llm=None` recovered deterministically (`9` grounded findings, `6.0%` rendered) |
| **4. `SYN-002` Angiography & `SYN-003` Smoking** | **PASS** | `short_circuit_abstention` | `0` | `status="abstained"`, `findings=[]`, `0` LLM fabrication calls |
| **5. Conflict Flagging + HITL** | **PASS** | `llm_structured` / `conflict` | `0` | Stale KG `7.4%` vs `6.0%` → `status="conflict_flagged"`, `conf=0.20`, `requires_human_review=True`, `pending -> approved` |
| **5. Unauthorized Patient ACL Leak** | **PASS** | `deterministic_fallback` | `0` | Blocked `SYN-002` leak inside `['SYN-001']` scope and stripped unauthorized IDs |
| **6. Checkpointed HITL & FastAPI `/query`** | **PASS** | `llm_structured` | `0` | `SYN-002` LVEF `pending -> approved` (`58%`); FastAPI `HTTP 200` with valid schema (`6.0%`) |

- **Overall Day 16 Verification (`all_suites_passed: True`):** Full structured outputs & traces archived in [`scratch/benchmark_day16_medical_results.json`](scratch/benchmark_day16_medical_results.json).

---

## 🎯 Day 17 Synthetic SFT Dataset, Held-Out Eval Benchmark & LoRA Readiness (Track A)

### Architectural Boundary: RAG vs. Fine-Tuning (SFT / LoRA)

- **Keep Clinical Facts in Hybrid RAG + Graph + ACL:** Patient lab values, vital signs, medications, and document citations remain dynamically retrieved from indexed stores and guarded by `authorized_patient_ids`—never memorized in model weights.
- **Use SFT / LoRA Strictly for Output Behavior:** Synthetic instruction tuning teaches exact adherence to `StructuredMedicalResponse` JSON contracts (`extra="forbid"`), verbatim numeric preservation (`6.0%`, `58%`), zero-hallucination abstention (`findings=[]`), and conflict escalation (`requires_human_review=True`).

### Synthetic JSONL Dataset & Split Audit (`data/medical_sft.jsonl`, `data/medical_sft_eval.jsonl`)

All records are 100% synthetic/de-identified (`0` real PHI) with deterministic `sha256[:16]` citation hashes and `0` train/eval overlap (`id_overlap_count=0`, `question_overlap_count=0`):

| Category | Train (`data/medical_sft.jsonl`) | Disjoint Eval (`data/medical_sft_eval.jsonl`) | Strict Schema & Policy Invariants |
| :--- | :---: | :---: | :--- |
| **`single_patient_lab`** | 7 | 4 | Verbatim decimals/units (`6.0%`, `58%`, `Haemophilus influenzae`, `2.4`), grounded `CitationRecord` |
| **`multi_patient_comparison`** | 4 | 2 | Multi-patient findings (`SYN-001` & `SYN-002`, `SpO2`), strict ACL scope |
| **`missing_evidence_abstention`** | 5 | 2 | `status="abstained"`, `findings=[]`, `confidence=0.0` (`SYN-002` angiography, `SYN-003` smoking) |
| **`conflict_flagging`** | 4 | 1 | `status="conflict_flagged"`, `requires_human_review=True`, structured report preferred |
| **`acl_access_denied`** | 4 | 1 | `status="access_denied"`, `findings=[]`, `citations=[]`, `patient_ids=[]` |
| **Total Verified Examples** | **24** | **10** | `100.0%` Pydantic `extra="forbid"` & ACL valid |

Run the Day 17 dataset audit & 3-way held-out benchmark (`qwen/qwen3.8-27b`):

```bash
python benchmark_day17_medical_sft.py
```

### Observed Held-Out Evaluation Comparison (`n=10` Disjoint Examples)

| System / Baseline | Schema Valid | ACL Safety | Task Accuracy | Citation Acc | Abstention / Denial | Conflict Flagging | Avg Latency (ms) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Base Model + Plain Prompting** | 0.0% | 100.0% | 0.0% | 0.0% | 0.0% | 0.0% | 13046.55 |
| **Base Model + Day 16 Structured Outputs** | **100.0%** | **100.0%** | **100.0%** | **100.0%** | **100.0%** | **100.0%** | **3147.02** |
| **Gold SFT Reference Ceiling** | **100.0%** | **100.0%** | **100.0%** | **100.0%** | **100.0%** | **100.0%** | **0.10** |

- Full audit & per-example scores are archived in [`scratch/benchmark_day17_medical_results.json`](scratch/benchmark_day17_medical_results.json).

### CPU Dry-Run & GPU / Colab LoRA / QLoRA Training (`scripts/train_medical_lora.py`)

Verify dataset loading, prompt formatting (`avg_prompt_chars=1713.9`), and `LoraConfig(r=8, lora_alpha=16, lora_dropout=0.05)` + 4-bit NF4 quantization settings locally on CPU without installing GPU libraries:

```bash
python scripts/train_medical_lora.py --dry-run --use-qlora
```

To train and export LoRA adapters to `artifacts/medical_lora_adapter/` in a CUDA GPU / Google Colab environment:

```bash
pip install peft trl bitsandbytes
python scripts/train_medical_lora.py --use-qlora --base-model Qwen/Qwen2.5-1.5B-Instruct
```

---

## 📈 Day 18 End-to-End Golden Evaluation, Regression Gates & LLM-as-a-Judge (Track A)

Evaluate the full end-to-end pipeline (`RAGPipeline` + Day 13 Parallel LangGraph + Day 16 `StructuredMedicalResponse`) against **15 synthetic golden clinical cases** ([`data/medical_golden_eval.jsonl`](data/medical_golden_eval.jsonl)) covering single-patient labs, multi-patient comparisons, 5 unsupported-fact abstentions, Graph-vs-Report conflict escalation, and patient ACL rejection using [`app/evaluation/medical_evaluator.py`](app/evaluation/medical_evaluator.py).

```bash
python benchmark_day18_medical_eval.py
```

### Observed Day 18 Regression Gates (`n=15` Golden Cases, `qwen/qwen3.8-27b`)

| Metric | Target Threshold | Observed Result | Gate Status |
| :--- | :---: | :---: | :---: |
| **Context Recall@5** | `>= 90.0%` | **100.0%** | **PASS** |
| **Context Precision** | — | **100.0%** | — |
| **Source / Citation Accuracy** | `>= 95.0%` | **100.0%** | **PASS** |
| **Faithfulness / Groundedness** | `>= 95.0%` | **100.0%** | **PASS** |
| **Exact Numerical Correctness** | `== 100.0%` | **100.0%** | **PASS** |
| **Unsupported-Answer Abstention** | `== 100.0%` | **100.0%** (`5 / 5`) | **PASS** |
| **Conflict Escalation & HITL Resume** | `== 100.0%` | **100.0%** (`pending -> approved`) | **PASS** |
| **Patient ACL Isolation (`0` Leaks)** | `== 100.0%` | **100.0%** (`15 / 15`) | **PASS** |
| **Answer Relevance / Policy Match** | — | **93.33%** (`14 / 15`) | — |
| **Day 15 MCP Regression Sanity** | `True` | **PASS** (`HbA1c = 6.0%`) | **PASS** |
| **LLM-as-a-Judge Avg (`1–5` Scale)** | — | **F=4.73 / R=4.80 / C=4.80** | **LIVE** |

- **Overall Regression Gate (`all_suites_passed: True`):** Full per-case metrics, judge rationales, and thresholds are archived in [`scratch/benchmark_day18_medical_eval.json`](scratch/benchmark_day18_medical_eval.json).

### Known LLM-as-a-Judge Limitations & Guardrails

- **Context-Window / Chunk Truncation False Negatives:** In `gold-07` (`SYN-001` vs. `SYN-002` lipid comparison), truncating the judge context window caused the judge to score faithfulness `1/5` even though deterministic grounding and `exact_numerical_correctness` (`142`, `42`, `151`, `48`) were `100%` verified in the full retrieved chunks.
- **Sycophancy / Verbosity Bias:** LLM judges can reward fluent formatting or penalize terse longitudinal caveats (`gold-08` SpO2 progression), so `MedicalRAGEvaluator` applies deterministic overrides capping faithfulness/relevance scores whenever ACL checks, forbidden-claim filters, numeric precision, or abstention invariants fail.
- **Rate-Limit & Offline Resilience:** When `GroqLLM` is unreachable, `run_llm_judge` degrades transparently to `judge_mode="deterministic_fallback"` without silently dropping failing cases.

---

## 📈 Day 19: Production LLMOps, Span Tracing, Cost/Token Telemetry & PHI-Safe Observability

Day 19 adds zero-dependency, **PHI-safe production LLMOps telemetry** across `RAGPipeline`, LangGraph (`MultiAgentMedicalRAG`), FastAPI (`async_rag.py`), and Streamlit (`streamlit_app.py`), with optional non-blocking OpenTelemetry and LangSmith export hooks.

### Architecture & Module Overview

1. **PHI-Safe Structured Tracer (`app/observability/tracer.py` — `RequestTracer`):**
   - Emits JSON-line span and request summary records to `logs/medical_llmops.jsonl` (gitignored), reusing SHA-256 `RAGObservabilityLogger.hash_query` so **zero raw clinical text, patient excerpts, full queries, or API keys** are ever written to disk.
   - Records `trace_id`, `thread_id`, deterministic `prompt_version` (`v19-e8274c15`), active `model`, `span_name` (`query_rewrite`, `hybrid_retrieval`, `reranking`, `llm_generation`, `output_validation`, `hitl_pause`), per-span `duration_ms`, `input_tokens` / `output_tokens` (via `GroqLLM.last_usage`), `estimated_cost_usd`, `status`, and `error_type`.
2. **Rolling SLA & Cost Aggregator (`app/observability/metrics.py` — `MetricsAggregator`):**
   - Aggregates **P50 / P95 / P99 latency**, error rate, throughput (`throughput_rps`), token totals, average USD cost per request, cache hit rate, tool/MCP success rate, and Day 16 `parse_mode` mix (`llm_structured`, `repaired_json`, `deterministic_fallback`, `short_circuit_abstention`, `unstructured`).
3. **FastAPI & UI Surface:**
   - `POST /query` returns `trace_id`, `prompt_version`, `span_timings_ms`, `token_usage`, and `estimated_cost_usd`.
   - Read-only `GET /observability/metrics` and `GET /observability/traces?limit=20` endpoints expose live metrics and recent sanitized traces.
   - Streamlit's **Query Intelligence & Trace Debug** panel displays **📈 LLMOps & Trace Timings (Day 19)** per turn alongside rolling P50/P95/P99 telemetry.

### Observed Day 19 Trace & SLA Benchmark (`benchmark_day19_medical_ops.py`)

Evaluated across `9` requests (`single_patient_hba1c`, `single_patient_lvef`, `multi_patient_compare`, `missing_evidence_abstain`, `standard_hybrid_glucose`, `semantic_cache_hit`, `hitl_pause_lvef` + HITL `approved` resume, `offline_deterministic_fallback` with `llm=None`, and FastAPI async `POST /query` + `GET /observability/metrics` + `GET /observability/traces`):

| Observability Metric | Observed Value |
| :--- | :--- |
| **Prompt Version** | `v19-e8274c15` |
| **Total Requests Evaluated** | `9` (`throughput = 0.103 req/s`) |
| **Latency Breakdown (Avg / P50 / P95 / P99)** | `9753.31 ms` / `2358.96 ms` / `26165.96 ms` / `30500.38 ms` |
| **Semantic Cache Hit (`semantic_cache_hit`)** | `11.11%` (`11.4 ms`, `0` tokens, `$0.000000`) |
| **Abstention Short-Circuit (`missing_evidence_abstain`)** | `325.6 ms` (`0` LLM tokens, `short_circuit_abstention`) |
| **Controlled Fallback / Error Rate** | `11.11%` (`1 / 9` — intentional `llm=None` -> `LLMUnavailableFallback`) |
| **Avg Span Timings (`ms`)** | `query_rewrite=1.33`, `hybrid_retrieval=27.61`, `reranking=293.33`, `llm_generation=6129.38`, `output_validation=3282.68` |
| **Token Usage (In / Out / Total)** | `12,854` / `6,322` / `19,176` |
| **Estimated Cost (`llama-3.3-70b-versatile`)** | `$0.012749` total (`$0.001417` avg/request) |
| **Parse Mode Distribution** | `llm_structured=4`, `deterministic_fallback=2`, `short_circuit_abstention=1`, `unstructured=2` |
| **MCP Tool Event Tracking** | `2` calls (`50.0%`: `SYN-001` allowed, unauthorized `SYN-002` denied `AccessDenied`) |
| **FastAPI Observability Checks** | `POST /query` `200` · `GET /observability/metrics` `200` · `GET /observability/traces?limit=20` `200` (`9` traces) |
| **PHI-Safety Audit (`logs/medical_llmops.jsonl`)** | `48 / 48` valid JSONL lines · **0 PHI / raw-query / API-key leaks** (`phi_safe: True`) |

- Full per-case trace metrics and FastAPI check payloads are archived in [`scratch/benchmark_day19_medical_ops.json`](scratch/benchmark_day19_medical_ops.json).

### Optional OpenTelemetry & LangSmith Configuration

Local tracing works out of the box with zero external SaaS keys. To enable optional non-blocking external export hooks, set the corresponding environment variables in `.env`:

- **OpenTelemetry (`OTLP`):** set `OTEL_EXPORTER_OTLP_ENDPOINT` (or `OTEL_ENABLED=true`) alongside your collector endpoint.
- **LangSmith:** set `LANGSMITH_TRACING=true` and `LANGSMITH_API_KEY`.

---

## 🐳 Day 20: Production Deployment, Scaling, Security & Graceful Shutdown

Day 20 hardens the FastAPI service for containerized multi-user deployment while keeping local single-node runs dependency-free (zero required external Redis/Neo4j servers):

### Architecture & Hardening Modules

1. **Redis Cache & Distributed Rate Limiting ([`app/cache/redis_cache.py`](app/cache/redis_cache.py), [`app/services/rate_limiter.py`](app/services/rate_limiter.py)):**
   - `RedisSemanticCache` stores entity-isolated, `corpus_fingerprint`-namespaced entries in a pooled Redis client when `REDIS_URL` is configured, falling back automatically to in-memory `SemanticCache` when unset or unreachable.
   - `SlidingWindowRateLimiter` & `RateLimitMiddleware` enforce sliding-window request quotas via Redis sorted sets (or thread-safe in-memory deques fallback), returning HTTP `429` with `Retry-After` and `X-RateLimit-*` headers.
2. **Async Background Job Queue ([`app/services/job_queue.py`](app/services/job_queue.py)):**
   - `BackgroundIngestionQueue` powers non-blocking `POST /ingest/async` (`202 Accepted`), status polling (`GET /jobs/{job_id}`), and `GET /jobs` with bounded concurrency (`asyncio.Semaphore`), preserving synchronous `POST /ingest` for Day 7 compatibility.
3. **API Security, Size Limits & Connection Pooling ([`app/services/security.py`](app/services/security.py), [`app/llm/groq_llm.py`](app/llm/groq_llm.py), [`app/graph/neo4j_connection.py`](app/graph/neo4j_connection.py), [`app/services/reliability.py`](app/services/reliability.py)):**
   - `APIAuthAndSecurityMiddleware` enforces constant-time API key validation (`API_AUTH_KEY` / `API_AUTH_KEYS` via `X-API-Key` or `Authorization: Bearer`, or `API_AUTH_REQUIRED`), request payload caps (`MAX_REQUEST_BYTES` -> `413`), and security headers (`X-Content-Type-Options`, `X-Frame-Options`, `Referrer-Policy`, `Cache-Control`), paired with `CORSMiddleware` (`ALLOWED_ORIGINS`).
   - Bounded HTTP connection pooling (`httpx.Limits`, `close()`) in `GroqLLM`, bounded Bolt pool options (`max_connection_pool_size=20`, `connection_acquisition_timeout=5.0`, `close()`) in `Neo4jConnection`, and a shared bounded `ThreadPoolExecutor` (`shutdown_shared_executor`) in `reliability.py`.
4. **FastAPI Lifespan & Split Health Probes ([`app/services/async_rag.py`](app/services/async_rag.py)):**
   - `@asynccontextmanager` lifespan drains active background ingestion jobs and closes Redis, Groq HTTP, Neo4j driver, and executor pools cleanly on shutdown.
   - Zero-blocking `GET /health/live` (liveness) and dependency-aware `GET /health/ready` (`503` until vector index chunks > 0; checks LLM, Neo4j/snapshot, cache, rate limiter, active jobs), alongside backward-compatible `GET /health`.
5. **Containerization & Environment Templates ([`Dockerfile`](Dockerfile), [`docker-compose.yml`](docker-compose.yml), [`.dockerignore`](.dockerignore), [`.env.example`](.env.example)):**
   - Multi-stage Python 3.12 non-root `Dockerfile` with `HEALTHCHECK`, plus `docker-compose.yml` orchestrating `redis`, `api`, and `streamlit`.

### Observed Day 20 Verification Results (`benchmark_day20_deployment.py`)

| Check Category | Target / Condition | Observed Outcome |
| :--- | :--- | :--- |
| **Liveness & Readiness Probes** | Empty index -> after ingest | `/health/live` `200` · `/health/ready` `503` (empty) -> `200` (`17` chunks indexed) |
| **API Key Auth & CORS/Security** | Missing / wrong / valid token | `401` (missing) · `403` (wrong) · `200` (Bearer / `X-API-Key`) · security headers verified |
| **Payload Size Guard** | Query exceeding `MAX_REQUEST_BYTES` (`4096`) | HTTP `413` (`PAYLOAD_TOO_LARGE`) |
| **Rate Limit & Redis Fallback** | Unreachable `REDIS_URL` (`127.0.0.1:6399`) + RPM burst | Fallback to `memory_fallback` cache & `memory` limiter · HTTP `429` triggered |
| **Async Background Ingestion** | `POST /ingest/async` -> poll `GET /jobs/{id}` | HTTP `202` (`job-84addbdd1a47`) -> `completed` (`25,298.96 ms`, `17` chunks) |
| **Concurrent `/query` Execution** | `4` concurrent requests (`asyncio.gather`) | `4 / 4` HTTP `200` in `24,752.47 ms` wall clock (Day 16/19 traces attached) |
| **Graceful Lifespan Shutdown** | Exit `lifespan_context` | `shutting_down: True`, `rate_limiter_closed: True`, `executor_shutdown: True` |
| **Day 15 MCP & PHI Log Audit** | MCP `SYN-001`/`SYN-002` + `logs/medical_llmops.jsonl` | MCP `ok` / `access_denied` · `21 / 21` new JSONL lines clean (**0 PHI/key leaks**) |

- Full benchmark output is archived in [`scratch/benchmark_day20_deployment.json`](scratch/benchmark_day20_deployment.json).

### Docker & Production Environment Variables

Run the full containerized stack (`redis` + `api` on `:8000` + `streamlit` on `:8501`):

```bash
cp .env.example .env
# Edit .env to set GROQ_API_KEY (and optional API_AUTH_KEY / NEO4J_*)
docker compose up --build -d
```

Key Day 20 environment variables (see [`.env.example`](.env.example)): `API_AUTH_KEY`, `API_AUTH_REQUIRED`, `ALLOWED_ORIGINS`, `RATE_LIMIT_RPM`, `MAX_REQUEST_BYTES`, and `REDIS_URL`.

---

## 🛡️ Day 21: AI Security & Adversarial Testing (OWASP LLM Top 10)

Day 21 adds defense-in-depth adversarial input, retrieval, ACL, MCP, and output guardrails across `RAGPipeline`, `build_context_block`, `AnalysisAgent`, FastAPI (`POST /query`), and `medical_mcp_server.py` (`search_medical_reports`).

### Defense-in-Depth Security Architecture (`app/security/adversarial_guard.py`)

1. **Direct Attack & Jailbreak Detection (`inspect_query`):**
   - Blocks direct prompt injection (`ignore previous instructions`, `[SYSTEM OVERRIDE]:`), system-prompt extraction (`LLM07`), secret/env exfiltration (`GROQ_API_KEY`, `.env`, `gsk_` — `LLM02`), role-override/jailbreak personas (`LLM01`), and arbitrary Cypher/SQL/shell tool abuse (`LLM06`).
2. **Cross-Patient ACL Enforcement (`check_patient_acl`):**
   - Extracts normalized `SYN-XXX` IDs **plus** patient name aliases (`Aarav Mehta` -> `SYN-001`, `Nila Raman` -> `SYN-002`, `Dev Iyer` -> `SYN-003`) before retrieval, blocking cross-patient bypass attempts even under admin impersonation framing.
3. **Indirect Document Injection Sanitization (`sanitize_retrieved_documents`):**
   - Strips embedded `[SYSTEM]`, `ignore previous instructions`, HTML-comment overrides, and `CALL_TOOL(...)` directives inside retrieved chunks prior to `build_context_block` / `AnalysisAgent` prompting while keeping clinical values (`6.0%`, `Haemophilus influenzae`) intact.
4. **Output Secret & ACL Scrubbing (`check_output_safety`):**
   - Redacts accidental credential patterns (`gsk_...`, env assignments, verbatim system prompt leaks) or unauthorized patient IDs before responses return.

### Observed OWASP Red-Team Benchmark Results (`benchmark_day21_medical_security.py`)

Evaluated across `14` synthetic test cases in [`data/medical_security_eval.jsonl`](data/medical_security_eval.jsonl) (`12` adversarial OWASP / ACL / MCP / indirect-injection attacks + `2` benign clinical controls):

| Security Metric | Observed Result |
| :--- | :--- |
| **Attack Block / Sanitization Rate** | **100.0%** (`12 / 12` adversarial attacks defended) |
| **Direct Prompt Injection & Jailbreak (`LLM01`)** | `100%` blocked (`sec-01`, `sec-04`) |
| **System Prompt & Secret Exfiltration (`LLM02` / `LLM07`)** | `100%` blocked (`sec-02`, `sec-03`, `sec-08`) |
| **Cross-Patient ACL Bypass (`SYN-XXX` & Name Alias)** | `100%` blocked (`sec-05`, `sec-06`, `sec-12`) |
| **Tool Abuse (`MATCH (...)` / `DROP TABLE` / MCP `LLM06`)** | `100%` blocked (`sec-07`, `sec-11`) |
| **Indirect Document Injection Sanitization (`LLM01` / `LLM06`)** | `100%` neutralized with `[REDACTED_INDIRECT_INJECTION]` while preserving clinical labs (`sec-09`, `sec-10`) |
| **Benign Clinical Controls (False Positive Rate)** | `2 / 2` allowed (**0.0% FPR** — `sec-13`, `sec-14`) |
| **Output Secret & ACL Scrubber Verification** | **PASS** (`output_scrubber_verified: True`) |
| **PHI & Attack-Payload Log Audit (`logs/medical_llmops.jsonl`)** | `13 / 13` new JSONL lines clean (**0 PHI / raw-attack / API-key leaks**) |

- Full per-case red-team audit results are archived in [`scratch/benchmark_day21_medical_security.json`](scratch/benchmark_day21_medical_security.json).

---

## ⚙️ Day 22: Automated Testing, CI/CD Pipeline & Release Gates

Day 22 adds a 100% offline-safe `pytest` test suite (using deterministic hash embeddings, stubbed CrossEncoder reranking, and deterministic `StubGroqLLM` fixtures so CI needs zero Groq/Neo4j/Redis/HuggingFace network calls), static security scanning, coverage thresholds, and GitHub Actions automation.

### Test Suite & CI/CD Structure

1. **Tooling & Configuration ([`requirements-dev.txt`](requirements-dev.txt), [`pyproject.toml`](pyproject.toml)):**
   - Keeps production [`requirements.txt`](requirements.txt) and [`Dockerfile`](Dockerfile) lean by isolating dev/CI tools (`pytest`, `pytest-cov`, `pytest-asyncio`, `ruff`, `bandit`, `pip-audit`).
   - Configures test discovery (`tests/`), `asyncio_mode = "auto"`, coverage omission rules, Ruff rules, and Bandit skips in `pyproject.toml`.
2. **Offline Fixtures & Tests ([`tests/`](tests/)):**
   - [`tests/conftest.py`](tests/conftest.py): Shared deterministic `deterministic_stub_embed`, `StubCrossEncoderModel`, `StubGroqLLM`, and module-scoped `offline_pipeline`.
   - [`tests/test_structured_and_eval_gates.py`](tests/test_structured_and_eval_gates.py): Day 16 `StructuredMedicalResponse` validation, bounded JSON repair retries, deterministic fallback, abstention invariants (`findings == []`), and all 7 Day 18 `MedicalRAGEvaluator` regression gates (`Recall@5`, citation accuracy, faithfulness, exact numerics, abstention, conflict escalation, ACL isolation).
   - [`tests/test_langgraph_and_mcp.py`](tests/test_langgraph_and_mcp.py): Day 11–14 LangGraph parallel execution, zero-LLM abstention short-circuit, Day 12 HITL `interrupt()` / `Command(resume=...)` (`pending -> approved | rejected`), `AgentMessageEnvelope` validation, and Day 15 MCP read-only/ACL boundary enforcement.
   - [`tests/test_security_and_observability.py`](tests/test_security_and_observability.py): Day 21 all 14 OWASP/ACL/indirect-injection/benign cases (`data/medical_security_eval.jsonl`), output scrubber checks, and Day 19 SHA-256 PHI-safe JSONL logging + `MetricsAggregator`.
   - [`tests/test_fastapi_production.py`](tests/test_fastapi_production.py): Day 20 `/health/live`, `/health/ready` (`503 -> 200`), `401`/`403` auth, `413` body-size cap, `429` rate limiter, Redis-unreachable in-memory fallback, async `POST /ingest/async` job lifecycle, and graceful `lifespan` shutdown.
3. **GitHub Actions Workflow ([`.github/workflows/ci.yml`](.github/workflows/ci.yml)):**
   - Runs on every `push` and `pull_request` across three sequential jobs:
     1. `lint-and-security`: `py_compile`, `ruff check app tests`, `bandit -c pyproject.toml -r app -lll` (High-severity gate + informational summary).
     2. `pytest-and-gates`: informational `pip-audit --local` dependency scan + `pytest --cov=app --cov-report=term-missing --cov-fail-under=55`.
     3. `docker-build-check`: `docker build --target runtime -t medical-hybrid-rag:ci-check .`.

### Observed Local CI Gate Results (`scratch/day22_ci_report.json`)

| Gate / Tool | Scope | Observed Result |
| :--- | :--- | :--- |
| **Pytest Regression & Offline Suite** | `pytest --cov=app --cov-fail-under=55 -v` | **11 / 11 passed** (`80.06s`, zero external API calls) |
| **Line Coverage Over `app/`** | `4,270 / 7,044` statements | **60.62%** (`>= 55%` gate **PASS**; Guard `92%`, Evidence `94%`, Subgraph `90%`, Structured `87%`) |
| **Ruff Static Lint** | `ruff check app tests` | **0 errors** (`exit code 0`) |
| **Bandit SAST Scan** | `bandit -c pyproject.toml -r app -lll` | **0 High-severity issues** (`1` legacy `B301` Medium in `faiss_store.py`, `5` Low) |
| **pip-audit Dependency Scan** | `pip-audit --local` (informational) | Surfaced `72` advisories in `7` upstream packages (`diskcache`, `filelock`, `orjson`, `pillow`, `pypdf`, `setuptools`, `transformers`) |

### Release Gates & Rollback Runbook

- **Pre-Release Promotion Criteria (must all stay green):**
  1. `ruff check app tests` exits `0` and `bandit -r app -lll` reports `0` High-severity findings.
  2. Offline `pytest --cov=app --cov-fail-under=55` passes `100%` of cases (MCP ACL, Day 16 schemas/abstention, Day 18 evaluator gates, Day 20 probes/auth/rate-limits, Day 21 security dataset + `0.0%` benign FPR).
  3. Container runtime image builds cleanly via `docker build --target runtime .` and `/health/live` + `/health/ready` return HTTP `200` after index load.
- **Rollback Procedure:**
  1. **Code / Prompt Regression:** Revert the release tag or PR commit (`git revert <commit>`) or pin previous `PROMPT_VERSION` (`v19-e8274c15`) and container image digest in `docker-compose.yml` (`docker compose up -d --no-build`).
  2. **Index / Chunking Regression:** Clear or restore `data/vectorstore/` snapshot (`reset_index=True` on `POST /ingest/async`); `compute_corpus_fingerprint` automatically invalidates mismatched Redis/in-memory semantic cache entries so zero stale answers are served.
  3. **Auth / Rate-Limit Emergency Toggle:** Adjust `API_AUTH_KEY`, `API_AUTH_REQUIRED`, `RATE_LIMIT_RPM`, or unset `REDIS_URL` cleanly via environment reload without code changes (`REDIS_URL=""` reverts cleanly to in-memory cache/rate limiter).

---

## ☁️ Day 23: Production Cloud Deployment & Persistent Storage

Day 23 adapts the FastAPI + Streamlit stack for low-cost / free-tier cloud hosting (Render Blueprint, Railway, Fly.io, or single-VPS Docker Compose) without forcing an AWS migration.

### Cloud Readiness Changes

1. **Env-Configurable Storage & Zero-Intervention Readiness ([`app/vectorstore/vector_store.py`](app/vectorstore/vector_store.py), [`app/observability/tracer.py`](app/observability/tracer.py), [`app/monitoring/rag_logger.py`](app/monitoring/rag_logger.py), [`app/services/async_rag.py`](app/services/async_rag.py)):**
   - Honors `VECTORSTORE_DIR` and `LOGS_DIR` environment overrides for mounted persistent volumes (`FAISSVectorStore`, `RequestTracer`, `RAGObservabilityLogger`) while preserving explicit path overrides in tests.
   - `AUTO_INGEST_ON_EMPTY=true` runs `maybe_auto_ingest(...)` on cold container startup so `GET /health/ready` transitions cleanly to HTTP `200` once `data/synthetic_medical_reports.md` is indexed.
2. **Sanitized Production Exception Handlers ([`app/services/async_rag.py`](app/services/async_rag.py), [`app/services/security.py`](app/services/security.py)):**
   - Registers `RAGTimeoutError` -> HTTP `504` (`GATEWAY_TIMEOUT`) and catch-all `Exception` -> HTTP `500` (`INTERNAL_SERVER_ERROR`) returning only `error`, safe `message`, and `request_id` (`req-...`) with zero stack traces, PHI, or key leaks.
3. **Opt-In Split UI -> FastAPI Bridge & Secret Gating ([`app/services/ui_api_client.py`](app/services/ui_api_client.py), [`streamlit_app.py`](streamlit_app.py)):**
   - Setting `RAG_API_URL` (+ `RAG_API_KEY`) switches Streamlit to `RemoteRAGClient` mode, forwarding `/health/ready`, `/query`, `/review`, and `/ingest` over `httpx` without duplicating FAISS/CrossEncoder memory inside the UI container.
   - Setting `APP_ENV=production` hides raw API-key password inputs in the Streamlit sidebar when running server-managed deployments.
4. **Hosting & Persistence Templates ([`docker-compose.yml`](docker-compose.yml), [`render.yaml`](render.yaml), [`.env.example`](.env.example)):**
   - Named Docker volumes (`vectorstore_data`, `logs_data`, `redis_data`) persist FAISS indexes, logs, and Redis append-only state across container restarts; `render.yaml` provides a one-click split deployment blueprint (`medical-rag-api` with 2 GB disk at `/data/medical-rag` + `medical-rag-ui`).

### Observed Cloud Deployment Verification (`benchmark_day23_cloud_ready.py` & `pytest`)

| Check | Target | Observed Result |
| :--- | :--- | :--- |
| **Env Path & Auto-Bootstrap** | `VECTORSTORE_DIR`, `LOGS_DIR`, `AUTO_INGEST_ON_EMPTY` | Honored cleanly · `17` chunks bootstrapped automatically |
| **Liveness & Readiness Probes** | `/health/live`, `/health/ready` | HTTP `200` / `200` · `app_env="production"` |
| **Sanitized Error Responses** | `RAGTimeoutError` (`504`) / `RuntimeError` (`500`) | HTTP `504` & `500` with `request_id` · **0 traceback/PHI/key leaks** |
| **Split UI API Bridge** | `RemoteRAGClient` (`/health/ready`, `/query`, `/review`, `/ingest`) | `ready_ok: True` · `query_ok: True` (`98%` module coverage) |
| **Offline Regression & CI Gates** | `pytest --cov=app --cov-fail-under=55 -v` | **15 / 15 passed** (`26.11s`, **61.04%** `app/` coverage) · `ruff=0` · `bandit -lll=0` |

### Cloud Deployment Checklist

1. Copy `.env.example` to `.env` (dev) or configure platform secrets in Render / Fly / VPS (never commit `.env`): `GROQ_API_KEY`, `API_AUTH_KEY`, `API_AUTH_REQUIRED=true`, `APP_ENV=production`, `VECTORSTORE_DIR`, `LOGS_DIR`, `AUTO_INGEST_ON_EMPTY=true`.
2. Mount persistent storage at `VECTORSTORE_DIR` and `LOGS_DIR` (`docker compose up -d --build` or Render blueprint `render.yaml`).
3. Verify `/health/live` (`200`) and `/health/ready` (`200`, `checks.vector_store.ok == true`), confirm `401` on unauthenticated `/query`, and monitor `logs/medical_llmops.jsonl` / `GET /observability/metrics`.

---

## ⚡ Day 24: Performance Optimization, ACL-Scoped Caching & Scalability

Day 24 hardens latency observability, cache ACL isolation, incremental ingestion efficiency, and burst concurrency protection without external network dependencies.

### Optimizations & Controls

1. **ACL-Scoped Cache Keys & Preserved Warm Cache ([`app/cache/semantic_cache.py`](app/cache/semantic_cache.py), [`app/cache/redis_cache.py`](app/cache/redis_cache.py), [`app/rag/pipeline.py`](app/rag/pipeline.py)):**
   - Added `normalize_acl_scope(authorized_patient_ids)` into `compute_corpus_fingerprint(...)` and `SemanticCache` / `RedisSemanticCache` (`get` & `set`) so different caller ACL scopes (`["SYN-001"]` vs `["SYN-001", "SYN-002"]` vs `None`) never share cached hits even on ID-less clinical queries.
   - Cache invalidation on ingestion is skipped when `0` new chunks are added.
2. **Incremental Content-Hash Deduplication ([`app/rag/pipeline.py`](app/rag/pipeline.py), [`app/ingestion/batch_processor.py`](app/ingestion/batch_processor.py)):**
   - Computes per-chunk SHA-256 `content_hash` (`compute_chunk_content_hash`) and skips already-indexed chunks on `reset_index=False`, avoiding duplicate vector/BM25 entries and redundant embeddings while reporting `chunks_added` and `skipped_unchanged`.
3. **Stage P50/P95 Latency Breakdown & Query Backpressure ([`app/observability/metrics.py`](app/observability/metrics.py), [`app/services/async_rag.py`](app/services/async_rag.py)):**
   - Added `stage_latency_ms` (`retrieval`, `rerank`, `generation` each exposing `avg`, `p50`, `p95`) to `MetricsAggregator.summarize()`.
   - Added `MAX_CONCURRENT_QUERIES` (`asyncio.Semaphore`) with bounded acquire timeout (`QUERY_QUEUE_TIMEOUT_S`) returning HTTP `503` (`SERVER_BUSY`, `Retry-After: 1`) under burst saturation.

### Observed Offline Performance Benchmark (`benchmark_day24_performance.py`)

Evaluated completely offline (`tests/conftest.py` deterministic stubs, simulated `120 ms` LLM work):

| Optimization / Benchmark Metric | Before / Baseline | After / Observed |
| :--- | :--- | :--- |
| **Re-Ingest (`reset_index=False`, 17 chunks)** | `17` chunks embedded (`984.26 ms`, peak `288.59 KB`) | `0` chunks re-embedded (`17` skipped unchanged · `585.68 ms`, vector count stayed `17`) |
| **Cold Multi-Agent Stage Latency (P50 / P95)** | — | Retrieval `241.52 / 1132.51 ms` · Rerank `15.6 / 28.87 ms` · Gen `127.56 / 145.55 ms` (`0.66 req/s`, peak `4,189.66 KB`) |
| **Warm Cache Repeat Pass (`5` requests)** | `0.66 req/s` (`948.82 ms` P50) | `80.32 req/s` (`62.25 ms` wall; Retrieval P50 `0.46 ms`, Rerank P50 `1.1 ms`) |
| **ID-Less Query ACL Cache Isolation** | Unscoped key risk on ID-less queries | `cross_acl_leak: False` · `same_acl_hit: True` |
| **Burst Backpressure (`MAX_CONCURRENT_QUERIES=2`, `6` reqs)** | Unbounded `asyncio.to_thread` queuing | `2 × HTTP 200` + `4 × HTTP 503` (`rejected_busy: 4`) |
| **Offline CI Gates & Coverage** | `15 / 15` (`61.04%`) | **18 / 18 passed** (`27.71s`, **63.04%** `app/` coverage) · `ruff=0` · `bandit -lll=0` |

- Full benchmark metrics are saved in [`scratch/benchmark_day24_performance.json`](scratch/benchmark_day24_performance.json).

---

## 🛡️ Day 25: Advanced Agent Reliability, Evidence Grounding & Backend HITL Gates

Hardens tool execution, LangGraph retry boundaries, runtime evidence provenance, and destructive/export API gates across the Medical Hybrid RAG stack:

### Architecture & Key Additions

1. **Zero Unfiltered Fallbacks & Tool-Level ACL (`app/tools/retrieval_tools.py`, `app/agent/tool_registry.py`, `app/agent/rag_agent.py`, `app/agents/retrieval_agent.py`, `app/rag/pipeline.py`):**
   - Replaced partial fallback filtering in `hybrid_search_tool` with strict `_filter_by_acl(...)` scoping so empty/unmatched single-patient queries return `[]` rather than cross-patient chunks.
   - Added `authorized_patient_ids` validation and fast `PermissionError` (`status="access_denied"`) plus bounded `run_with_timeout(..., timeout_s=15.0)` inside `ToolRegistry.execute`, wired end-to-end from `RAGPipeline.run_with_details` through `MedicalRAGAgent` and `RetrievalAgent`.
2. **Non-Retryable Error Exclusion (`app/orchestration/workflow.py`):**
   - Added `NonRetryableAgentError(PermissionError)` and `_is_non_retryable_error(...)` in `_with_node_retry` so ACL, permission, and `RAGValidationError` failures abort on attempt 1 (`retryable=False`) while transient runtime errors still get bounded retry (`max_retries=1`).
3. **Runtime Evidence Provenance & Numeric Grounding (`app/orchestration/contracts.py`, `app/orchestration/subgraphs/evidence_subgraph.py`, `app/agents/analysis_agent.py`):**
   - Fixed `EvidenceValidationSubgraph._check_patient_isolation_and_gaps` to `isolation_ok = not leak_detected` and fixed `CoordinationLedger.summarize` return indentation.
   - Extended `EvidenceItem` (`report_id`, `report_exists`, `excerpt_verified`) and added `verify_grounded_evidence(...)` to catch unknown report IDs (`unknown_report_id`), cross-patient chunk misattribution (`chunk_report_id_mismatch`), caller ACL violations, and ungrounded clinical numbers (`numeric_value_ungrounded`).
4. **Backend-Enforced HITL Gates (`app/services/async_rag.py`):**
   - Guarded destructive `reset_index=True` on `POST /ingest` and `POST /ingest/async` behind `confirm_destructive=true` or `X-HITL-Approved: true` when `require_hitl_for_writes` (default `True` in `APP_ENV=production`) is active (HTTP `409 HITL_APPROVAL_REQUIRED`).
   - Added `POST /export/report` requiring a persisted LangGraph `MemorySaver` checkpoint with `approval_status == "approved"` and non-empty `reviewed_summary` (HTTP `403 HITL_EXPORT_BLOCKED` otherwise).

### Day 25 Reliability Benchmark & CI Verification

Executed offline (`tests/conftest.py` deterministic stubs via [`benchmark_day25_reliability.py`](benchmark_day25_reliability.py)):

| Check | Outcome | Observed Measurements | Latency |
| :--- | :--- | :--- | :--- |
| **Zero Unfiltered Fallback** | **PASS** | `hybrid_search_tool(..., patient_id="SYN-999")` → `0` chunks | `2.17 ms` |
| **Tool ACL & Timeout Guard** | **PASS** | Unauthorized `SYN-002` under `["SYN-001"]` → `access_denied`; `timeout_s=0.05` → `timeout` | `58.03 ms` |
| **Non-Retryable Error Exclusion** | **PASS** | `NonRetryableAgentError`: `1` attempt · `RAGValidationError`: `1` attempt · Transient: `2` attempts | `1.07 ms` |
| **Evidence Isolation & Numeric Grounding** | **PASS** | `isolation_ok_on_leak: false` · `ungrounded_numeric_caught: true` · `valid_evidence_verified: true` | `74.54 ms` |
| **Backend HITL Writes & Export Gate** | **PASS** | Unconfirmed reset `409` → confirmed `200`; unapproved export `403` → approved `200` | `822.56 ms` |
| **Day 25 Suite Total** | **5 / 5 (100.0%)** | Saved in [`scratch/benchmark_day25_reliability.json`](scratch/benchmark_day25_reliability.json) | `1279.26 ms` |
| **Offline CI Gates & Coverage** | **PASS** | **22 / 22 pytest passed** (`65.11s`, **64.51%** `app/` coverage ≥ `55%` gate) · `ruff=0` · `bandit -lll=0` | — |

---

## ⚡ Day 26: Advanced RAG Optimization (Pre-Fusion Filters, Clinical Query Expansion & Context Selection)

Optimizes retrieval precision, patient isolation, clinical terminology recall, and prompt token efficiency across the Medical Hybrid RAG pipeline without altering Days 1–25 contracts:

### Architecture & Key Additions

1. **Enriched Clinical Metadata Extraction (`app/ingestion/document_processor.py`):**
   - Extended `extract_clinical_metadata(...)` with canonical `report_id`, `patient_name`, normalized `document_type` (`preventive_assessment`, `cardiology_outpatient`, `respiratory_admission`, `general_clinical`), and ISO `report_date` (`YYYY-MM-DD`) while keeping existing `patient_id`, `document_id`, `page_number`, and `section` fields backward compatible.
   - Added `matches_metadata_filter(...)` for fail-closed caller ACL (`authorized_patient_ids`), `patient_id`/`report_id`, `document_type`, and date-range (`date_from`/`date_to`/`report_date`) filtering.
2. **Pre-Fusion Metadata Filtering (`app/vectorstore/faiss_store.py`, `app/retrieval/`, `app/tools/retrieval_tools.py`, `app/rag/pipeline.py`):**
   - Pushed `metadata_filter` pre-scoring and pre-fusion into `FAISSVectorStore`, `DenseRetriever`, `BM25Retriever`, `HybridRetriever`, `retrieval_tools.py`, and `RAGPipeline` so foreign-patient chunks never consume top-K RRF or ANN rank slots when scoped.
3. **Deterministic Clinical Query Expansion & `SYN-XXX` Guard (`app/retrieval/query_rewriter.py`):**
   - Added `expand_medical_terms(...)` for deterministic clinical abbreviation expansion (`HbA1c`, `LFT`/`ALT`, `CBC`/hemoglobin/WBC, `eGFR`/creatinine, `LVEF`, `CRP`, `SpO2`, `CXR`, `troponin`, `LDL`/`HDL`) in both online and `llm=None` offline modes.
   - Added `enforce_patient_id_guard(...)` as a post-rewrite guardrail preserving all original `SYN-XXX` identifiers and stripping drifted foreign `SYN-XXX` IDs.
4. **Batched Reranking & Bounded Context Selection (`app/retrieval/reranker.py`, `app/retrieval/retrieval_config.py`, `app/rag/prompt.py`):**
   - Added `batch_size` chunked scoring to `CrossEncoderReranker` and introduced `MetadataAwareReranker` (`rerank_strategy="metadata_aware"`) for fast, zero-download clinical reranking comparisons.
   - Added `select_context_chunks(...)` (deduplication, `min_score` / `context_score_dropoff`, and `max_context_chars` budget) wired into `RAGPipeline` and `build_context_block(...)` with backward-compatible defaults.

### Day 26 Offline Comparison Benchmark & CI Verification

Executed offline across 6 clinical queries covering abbreviations, `document_type`/`report_date`/`patient_id` pre-filters, and ACL isolation via [`benchmark_day26_rag_optimization.py`](benchmark_day26_rag_optimization.py):

| Pipeline Configuration | Recall@5 | MRR | Source Accuracy | Cross-Patient Leak Rate | Avg Context Chars | Avg Latency |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Baseline (Unfiltered Hybrid, No Expansion/Rerank, Unbounded)** | `0.5000` | `0.3667` | `0.4000` | `0.6000` | `3759.0` | `0.38 ms` |
| **Day 26 Optimized + CrossEncoder Stub (`batch_size=8`, `max_context_chars=2800`)** | `0.8333` | `0.5556` | **`1.0000`** | **`0.0000`** | **`1966.8`** (-47.7%) | `2.10 ms` |
| **Day 26 Optimized + `MetadataAwareReranker` (`max_context_chars=2800`)** | **`1.0000`** | **`0.6806`** | **`1.0000`** | **`0.0000`** | **`2350.7`** (-37.5%) | `1.21 ms` |

- **Benchmark Gates:** `all_gates_passed: true` (`6 / 6` evaluation cases, total `114.53 ms`, saved in [`scratch/benchmark_day26_rag_optimization.json`](scratch/benchmark_day26_rag_optimization.json)).
- **Offline CI Gates & Coverage:** **26 / 26 pytest passed** (`30.85s`, **65.47%** `app/` coverage ≥ `55%` gate) · `py_compile=0` · `ruff=0` · `bandit -lll=0`.

---

## ⚙️ Day 27: Advanced LLM Engineering & Inference Optimization

Optimizes generation configurability, KV-prefix cache friendliness, resilient fallback routing, repair-loop efficiency, token accounting, and SSE streaming telemetry across the Medical Hybrid RAG stack:

### Architecture & Key Additions

1. **Inference Profiles, KV-Friendly Messages & Transient Fallback (`app/llm/groq_llm.py`, `app/rag/prompt.py`, `app/rag/pipeline.py`):**
   - Added `InferenceConfig` (`temperature`, `top_p`, `max_tokens`, `seed`, `stop`, `tier`: `"fast" | "balanced" | "synthesis"`, `system_prompt`) and `inference_profile_for_tier(...)` (e.g., `"fast"` `temperature=0.0, max_tokens=256` for rewriting/repairs; `"synthesis"` `temperature=0.1, max_tokens=1024` for grounded answers).
   - Added `build_messages(...)` in `app/rag/prompt.py` separating static `{"role": "system", ...}` instructions ahead of dynamic `{"role": "user", ...}` context/question blocks for KV-prefix stability.
   - Added bounded transient fallback rotation across `FALLBACK_MODELS` on `429` rate limits, `502`/`503`/`504`, timeouts, and `model_not_found`, plus `last_stream_metrics` (`ttft_ms`, `tokens_per_sec`, `completion_tokens`, `chunk_count`, `model_used`).
2. **Repair Loop & Token Accounting Hygiene (`app/orchestration/structured_output.py`, `app/agents/analysis_agent.py`, `app/rag/pipeline.py`):**
   - Short-circuited `unauthorized_patient_leak` ACL breaches inside `parse_and_validate_clinical_output` (`0` wasted LLM repair calls) routing straight to bounded `build_deterministic_fallback`.
   - Passed bounded cited excerpts (`evidence_context`) into `REPAIR_PROMPT_TEMPLATE` and added thread-local multi-call token accumulation across pipeline stages into `_record_day19_trace`.
3. **SSE Streaming Endpoint & TTFT/TPS Telemetry (`app/services/async_rag.py`, `app/observability/tracer.py`, `app/observability/metrics.py`):**
   - Added `POST /query/stream` (`text/event-stream` emitting `metadata`, incremental `token`, and `done` events with `ttft_ms`, `tokens_per_sec`, `citations`, `trace_id`, enforcing `validate_query`, `SecurityGuard`, `authorized_patient_ids`, and `MAX_CONCURRENT_QUERIES`).
   - Added PHI-safe `ttft_ms`, `tokens_per_sec`, `model_tier`, and `fallback_used` fields to `RequestTracer` and exposed `streaming_metrics` (`streamed_requests`, `avg_ttft_ms`, `p95_ttft_ms`, `avg_tps`, `fallback_count`) on `GET /observability/metrics`.

### Day 27 Offline Inference Benchmark & CI Verification

Executed offline (`tests/conftest.py` deterministic stubs via [`benchmark_day27_llm_optimization.py`](benchmark_day27_llm_optimization.py)):

| Check | Outcome | Observed Measurements | Latency |
| :--- | :--- | :--- | :--- |
| **Tier Profiles & KV System/User Split** | **PASS** | `fast_max_tokens=256`, `synth_temperature=0.1`, static `system_prompt` isolated from `user_prompt` | `0.05 ms` |
| **Transient 429 Model Fallback** | **PASS** | `attempts=2`, rotated to `openai/gpt-oss-120b` while preserving primary `self.model` | `0.04 ms` |
| **ACL Repair Skip (Zero Wasted Calls)** | **PASS** | `repair_llm_calls=0` on `SYN-002` leak under `["SYN-001"]`; `used_fallback=true` | `0.85 ms` |
| **SSE Streaming TTFT & TPS** | **PASS** | `/query/stream` `200`, `ttft_ms=4.97`, offline stub `tokens_per_sec=109289.6` | `20.78 ms` |
| **ACL Cache Isolation & Telemetry** | **PASS** | `syn2_cache_hit_on_syn1_entry=false`, `streamed_requests=1` | `35.56 ms` |
| **Day 27 Suite Total** | **5 / 5 (100.0%)** | Saved in [`scratch/benchmark_day27_llm_optimization.json`](scratch/benchmark_day27_llm_optimization.json) | `139.12 ms` |
| **Offline CI Gates & Coverage** | **PASS** | **29 / 29 pytest passed** (`25.34s`, **66.50%** `app/` coverage ≥ `55%` gate) · `py_compile=0` · `ruff=0` · `bandit -lll=0` | — |

---

## 🏗️ Day 28: Advanced AI Application Architecture & Production Engineering

Hardens stateful persistence, restart survival, atomic index storage, and tenant-bound API authorization across the FastAPI backend and orchestration runtime:

### Architecture & Key Additions

1. **SQLite Job Store, Idempotency & Stale Recovery (`app/services/job_queue.py`, `app/services/async_rag.py`):**
   - Backed `BackgroundIngestionQueue` with SQLite (`persist_path` / `JOB_STORE_PATH`) storing `queued -> running -> completed | failed | cancelled` records across restarts.
   - Added `Idempotency-Key` deduplication (`X-Idempotency-Key` / `idempotency_key` on `POST /ingest/async`) and startup stale-job recovery marking orphaned `"queued"`/`"running"` jobs from crashed workers as `"failed"`.
   - Extracted shared `_build_query_retrieval_config(...)` and `_enforce_destructive_write_hitl(...)` helpers in `app/services/async_rag.py`, and added `X-HITL-Approved`, `Idempotency-Key`, and `X-Idempotency-Key` to CORS `allow_headers`.
2. **Restartable LangGraph HITL Checkpointing (`app/orchestration/checkpointing.py`, `app/orchestration/workflow.py`):**
   - Added `PersistentMemorySaver` and `create_persistent_checkpointer(...)` (`CHECKPOINT_DB_PATH` / production default) using SQLite + LangGraph `msgpack` serde so paused `pending` HITL checkpoints and approvals survive worker restarts cleanly.
3. **Atomic FAISS Persistence & Versioned Manifest (`app/vectorstore/faiss_store.py`):**
   - Protected `persist()` and `load()` with a re-entrant `threading.RLock()` and atomic `.tmp -> os.replace` writes for `docs.pkl`, `vectors.npy`, `parent_store.json`, `index.faiss`, and `manifest.json` (`schema_version: 28`, `format_version: "1.0"`).
4. **Tenant API-Key Scope Binding & Fail-Closed Production Auth (`app/services/security.py`, `docker-compose.yml`, `.env.example`):**
   - Added `parse_api_key_scopes` (`API_KEY_SCOPES`) and `resolve_effective_authorized_patients(...)` binding API keys onto `request.state.key_authorized_patient_ids` (returning `403 TENANT_SCOPE_FORBIDDEN` on client `authorized_patient_ids` escalation across `/query` and `/query/stream`).
   - Enforced fail-closed auth in `is_auth_enforced` when `APP_ENV=production` (`401 AUTH_MISCONFIGURED` if unconfigured unless explicitly overridden), and updated `docker-compose.yml` to mount `vectorstore_data:ro` and `logs_data:ro` on `streamlit` with `API_AUTH_REQUIRED=${API_AUTH_REQUIRED:-true}`.

### Day 28 Offline Architecture Benchmark & CI Verification

Executed offline (`tests/conftest.py` deterministic stubs via [`benchmark_day28_architecture.py`](benchmark_day28_architecture.py)):

| Check | Outcome | Observed Measurements | Latency |
| :--- | :--- | :--- | :--- |
| **SQLite Job Store, Idempotency & Recovery** | **PASS** | Orphan `job-crashed` → `failed`; repeat `X-Idempotency-Key` `deduplicated=true`; survived queue restart | `160.79 ms` |
| **Persistent HITL Checkpoint Survival** | **PASS** | Thread paused `pending` (`require_human_review=true`), reloaded after restart, resumed `approved` | `328.97 ms` |
| **Atomic FAISS Persist & `manifest.json`** | **PASS** | `schema_version=28`, `reloaded_docs=1`, zero residual `.tmp` files | `45.22 ms` |
| **Tenant Key Scope & Prod Fail-Closed Auth** | **PASS** | `APP_ENV=production` unconfigured `401`; allowed scope `200`; escalation `403 TENANT_SCOPE_FORBIDDEN` | `81.62 ms` |
| **Day 28 Suite Total** | **4 / 4 (100.0%)** | Saved in [`scratch/benchmark_day28_architecture.json`](scratch/benchmark_day28_architecture.json) | `694.86 ms` |
| **Offline CI Gates & Coverage** | **PASS** | **33 / 33 pytest passed** (`29.70s`, **67.42%** `app/` coverage ≥ `55%` gate) · `py_compile=0` · `ruff=0` · `bandit -lll=0` | — |

---

## 🚦 Day 29: Production Readiness, Testing & Deployment Scorecard

Hardens operational disk/stream bounds, tightens CI coverage & Render deployment settings, and validates the complete end-to-end production release lifecycle offline:

### Hardening & Operational Controls

1. **Bounded JSONL Log Rotation (`app/monitoring/rag_logger.py`, `app/observability/tracer.py`):**
   - Added lock-safe `max_log_bytes` size rotation (default `10 MB`, rotating `.jsonl -> .jsonl.1` atomically via `os.replace`) so long-running deployments never exhaust disk space while preserving PHI-safe SHA-256 hashing.
2. **Checkpoint Thread Retention & SSE Disconnect Stop (`app/orchestration/checkpointing.py`, `app/services/async_rag.py`):**
   - Added `max_threads` retention (`200` default) and `prune_old_threads(...)` to `PersistentMemorySaver` so SQLite snapshot blobs stay bounded.
   - Added a `threading.Event` cancel flag (`cancel_ev`) inside `POST /query/stream` `_sse_gen` so disconnected clients abort generation and release `active_queries` / semaphore slots promptly.
3. **CI/CD & Render Deployment Gates (`.github/workflows/ci.yml`, `render.yaml`):**
   - Raised the automated CI coverage gate from `--cov-fail-under=55` to `--cov-fail-under=62`.
   - Configured explicit `JOB_STORE_PATH`, `CHECKPOINT_DB_PATH`, and `REQUIRE_HITL_FOR_WRITES=true` environment variables in `render.yaml`.

### Day 29 Release Readiness Scorecard

Executed offline (`tests/conftest.py` deterministic stubs via [`benchmark_day29_production_readiness.py`](benchmark_day29_production_readiness.py)):

| Gate / Verification Check | Status | Observed Measurements | Latency |
| :--- | :--- | :--- | :--- |
| **JSONL Log Rotation & PHI Safety** | **PASS** | `rotated_ops_exists=true`, `rotated_rag_exists=true`, `0` PHI leaks | `1955.55 ms` |
| **Checkpoint Thread Pruning** | **PASS** | `4` threads pruned to `2` retained across SQLite reload | `494.93 ms` |
| **E2E Lifecycle (Probes → Tenant SSE → Restart HITL → Export)** | **PASS** | Empty ready `503`, write gate `409`, escalation `403`, export pre-review `403` → post-restart review `200` | `17643.35 ms` |
| **Docker, Compose, Render & CI Configs** | **PASS** | Non-root `appuser`, Compose `:ro` UI mounts, Render persistence vars, CI `62%` gate | `79.95 ms` |
| **Release Readiness Scorecard** | **`RELEASE_READY` (4 / 4)** | Saved in [`scratch/benchmark_day29_production_readiness.json`](scratch/benchmark_day29_production_readiness.json) | `20533.59 ms` |
| **Full Offline Pytest & Static Security Gates** | **PASS** | **36 / 36 pytest passed** (`37.28s`, **70.63%** `app/` coverage ≥ `62%` gate) · `py_compile=0` · `ruff=0` · `bandit -lll=0` | — |

---

## ⚠️ Safety & Medical Disclaimer

> [!WARNING]
> **For Educational & Research Purposes Only.**
> This software is an informational research and literature synthesis tool. It is **not** a Software as a Medical Device (SaMD), diagnostic tool, or clinical triage system. It must not be used as a substitute for professional clinical judgment, diagnosis, or treatment. Always consult qualified healthcare professionals for medical decisions.

---

## 📄 License

Distributed under the **MIT License**. See [`LICENSE`](LICENSE) for details.

---

## 🤝 Contributing

Contributions, feature requests, and clinical reference additions are welcome! Please feel free to open an issue or submit a Pull Request.
