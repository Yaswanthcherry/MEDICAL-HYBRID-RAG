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

## 📑 Table of Contents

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
    subgraph INGESTION["1. Ingestion Pipeline"]
        DOCS["Raw Clinical Documents\n(PDF, DOCX, TXT, MD)"] --> DP["DocumentProcessor\n(512 char chunks / 64 overlap)"]
    end

    subgraph INDEXING["2. Dual-Path Indexing"]
        DP --> DENSE_PATH["Dense Vector Path"]
        DP --> SPARSE_PATH["Sparse Lexical Path"]
        DENSE_PATH --> ST["SentenceTransformers\n(all-MiniLM-L6-v2)"] --> FAISS[("FAISS Vector Index\n(IndexFlatL2)")]
        SPARSE_PATH --> BM25[("Okapi BM25\nInverted Index")]
    end

    subgraph RETRIEVAL["3. Hybrid Retrieval & Fusion"]
        QUERY(["Clinician Query"]) --> QR1["Dense Search (top 2k)"]
        QUERY --> QR2["BM25 Search (top 2k)"]
        FAISS -.-> QR1
        BM25 -.-> QR2
        QR1 --> RRF["Reciprocal Rank Fusion\nRRF(d) = Σ 1/(k + rank)"]
        QR2 --> RRF
        RRF --> TOPK["Top-K Evidence Chunks\nwith Provenance Badges"]
    end

    subgraph GENERATION["4. Guardrailed Generation"]
        TOPK --> PROMPT["Context-Augmented Prompt\n+ Strict Clinical Guardrails"]
        QUERY --> PROMPT
        PROMPT --> GROQ["Groq LPU Engine\n(LLaMA-3.3 70B Versatile)"]
        GROQ --> STREAM["Streaming Clinical Answer\n+ Verified Source Citations"]
    end
```

---

## ✨ Key Features

- **🔀 Three Retrieval Modes at Runtime**:
  - `Hybrid (Dense + BM25 via RRF)` – Maximum recall and precision.
  - `Dense Only (FAISS)` – Semantic exploratory search.
  - `Sparse Only (BM25)` – Strict keyword and abbreviation lookup.
- **⚡ Ultra-Fast Generation via Groq Cloud**:
  - Accelerated by Groq LPUs for near-instant time-to-first-token.
  - Supports `llama-3.3-70b-versatile`, `llama-3.1-8b-instant`, `mixtral-8x7b-32768`, and `gemma2-9b-it`.
- **💻 Interactive Streamlit Clinical Cockpit**:
  - **Clinical Consultation**: Streaming conversational interface with verified citation accordions.
  - **Click-to-Ask Clinical Chips**: Instant one-click queries for diabetes, hypertension, and asthma/COPD.
  - **Retrieval Comparison Studio**: Side-by-side benchmark comparing FAISS hits vs BM25 hits vs RRF fused ranks.
  - **Knowledge Base Inspector**: Real-time explorer of indexed chunks, character offsets, and source files.
  - **Consultation Export**: 1-click export of chat sessions with citations as formatted Markdown.
- **🛡️ Strict Medical Guardrails**:
  - System prompt enforces zero-hallucination: answers must be explicitly derived from retrieved context.
  - Mandates explicit non-finding statements when literature is insufficient.
- **📁 Multi-Format Parsing**:
  - Native loading of `.pdf`, `.docx`, `.txt`, and `.md` files.
  - 1-click loading of bundled clinical guidelines.
- **💾 Local Vector Store Persistence**:
  - Automatically caches and restores FAISS indexes and document pickles in `data/vectorstore/`.

---

## 📂 Repository Structure

```
medical hybrid rag/
├── app/
│   ├── __init__.py
│   ├── main.py                     # CLI entry point (ingest & query)
│   ├── ingestion/
│   │   ├── __init__.py
│   │   └── document_processor.py   # Multi-format parser & chunker (PDF, DOCX, TXT, MD)
│   ├── llm/
│   │   ├── __init__.py
│   │   └── groq_llm.py             # Groq API client with streaming support
│   ├── rag/
│   │   ├── __init__.py
│   │   ├── pipeline.py             # End-to-end RAG orchestrator
│   │   └── prompt.py               # Medical system prompt & context builder
│   ├── retrieval/
│   │   ├── __init__.py
│   │   ├── dense_retriever.py      # FAISS similarity search delegate
│   │   ├── bm25_retriever.py       # Okapi BM25 term frequency & IDF scoring
│   │   └── hybrid_retriever.py     # Reciprocal Rank Fusion (RRF) algorithm
│   └── vectorstore/
│       ├── __init__.py
│       ├── vector_store.py         # Abstract VectorStore interface
│       └── faiss_store.py          # Concrete FAISS FlatL2 + persistence
├── data/                           # Curated clinical practice guidelines
│   ├── asthma_copd_management.md
│   ├── hypertension_clinical_protocol.md
│   └── type_2_diabetes_guidelines.md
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

## 🔬 Retrieval Benchmark & Methodology

To demonstrate the quantitative advantage of Hybrid RRF over individual retrievers, navigate to the **"🔬 Retrieval Comparison & RRF Studio"** tab in the Streamlit application.

```
Example Query: "eGFR renal cutoff for Metformin lactic acidosis"
```

- **Dense FAISS Hit**: Identifies general paragraphs describing diabetic kidney disease and contraindications.
- **Sparse BM25 Hit**: Pins the exact phrase `"eGFR < 30 mL/min/1.73m²: Strictly contraindicated due to elevated risk of lactic acidosis"`.
- **Fused RRF Output**: Ranks the exact chunk at Rank #1, providing the LLM with unambiguous evidence and eliminating hallucination risk.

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
