# Contributing to Medical Hybrid RAG

Thank you for your interest in contributing to **Medical Hybrid RAG**! We welcome improvements to retrieval quality, clinical documentation, ingestion parsers, and UI components.

## Development Setup

1. **Fork and clone the repository:**
   ```bash
   git clone https://github.com/<your-username>/medical-hybrid-rag.git
   cd medical-hybrid-rag
   ```

2. **Set up a virtual environment:**
   ```bash
   python -m venv venv
   source venv/bin/activate  # Or `.\venv\Scripts\Activate.ps1` on Windows
   pip install -r requirements.txt
   ```

3. **Configure environment:**
   ```bash
   cp .env.example .env
   # Add your GROQ_API_KEY to .env
   ```

4. **Run the Streamlit application:**
   ```bash
   streamlit run streamlit_app.py
   ```

## Guidelines

- **Code Style:** Follow PEP 8 and use clear docstrings and type annotations.
- **Clinical Safety:** Ensure any changes to system prompts or retrieval pipelines prioritize factual grounding and citation fidelity over speculative generation.
- **Testing:** Verify both CLI (`python app/main.py ingest` and `python app/main.py query "..."`) and Streamlit web interface before submitting changes.
- **Pull Requests:** Provide a clear description of the problem solved, changes made, and test results.

