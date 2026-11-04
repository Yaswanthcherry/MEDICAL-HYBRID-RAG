import argparse
import os
import sys

# Configure UTF-8 for console output on Windows to prevent UnicodeEncodeError with medical symbols (>=, <=, micro, etc.)
if sys.platform.startswith("win"):
    try:
        if hasattr(sys.stdout, "reconfigure"):
            sys.stdout.reconfigure(encoding="utf-8")
        if hasattr(sys.stderr, "reconfigure"):
            sys.stderr.reconfigure(encoding="utf-8")
    except Exception:
        pass

# Ensure the app directory is on the Python path for absolute imports
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from rag.pipeline import RAGPipeline

DEFAULT_DATA_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "data"))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="medical-rag",
        description="Medical Hybrid RAG – High Precision Medical Document Q&A",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    # ── ingest ────────────────────────────────────────────────────────────────
    ingest_p = subparsers.add_parser("ingest", help="Ingest documents into the index")
    ingest_p.add_argument(
        "--data-dir",
        default=DEFAULT_DATA_DIR,
        help=f"Path to a directory or file to ingest (default: {DEFAULT_DATA_DIR})",
    )

    # ── query ─────────────────────────────────────────────────────────────────
    query_p = subparsers.add_parser("query", help="Ask a medical question")
    query_p.add_argument("question", type=str, help="The medical question to answer")
    query_p.add_argument(
        "--top-k", type=int, default=5, help="Number of documents to retrieve (default: 5)"
    )
    query_p.add_argument(
        "--mode",
        choices=["hybrid", "dense", "sparse"],
        default="hybrid",
        help="Retrieval mode: hybrid (default), dense (FAISS), or sparse (BM25)",
    )

    return parser


def main():
    args = build_parser().parse_args()

    try:
        from dotenv import load_dotenv
        load_dotenv()
    except ImportError:
        pass

    from vectorstore.faiss_store import FAISSVectorStore
    from llm.groq_llm import GroqLLM

    # Initialize FAISS vector store
    store = FAISSVectorStore()
    has_persisted = store.load()

    # Initialize Groq LLM if API key is set
    api_key = os.getenv("GROQ_API_KEY")
    llm = GroqLLM(api_key=api_key) if api_key else None

    pipeline = RAGPipeline(
        vector_store=store,
        llm=llm,
        top_k=getattr(args, "top_k", 5),
    )

    if args.command == "ingest":
        print(f"[*] Ingesting documents from '{args.data_dir}'...")
        chunks = pipeline.ingest(args.data_dir)
        print(f"[OK] Successfully indexed {len(chunks)} chunks into FAISS and BM25 indices.")

    elif args.command == "query":
        # BM25 is never persisted to disk; always rebuild it from the vector store
        # documents that were loaded above, so sparse retrieval works correctly.
        if store.document_count > 0 and not pipeline.bm25_retriever.documents:
            pipeline.bm25_retriever.index_documents(store._documents)

        if store.document_count == 0 and not pipeline.bm25_retriever.documents:
            print("[!] Warning: No documents found in index. Running ingestion on default data dir first...")
            if os.path.exists(DEFAULT_DATA_DIR):
                pipeline.ingest(DEFAULT_DATA_DIR)

        print(f"[*] Searching with mode: '{args.mode}' (top_k={args.top_k})...")
        if not api_key:
            print("[!] Note: GROQ_API_KEY is not set in environment or .env. Generating context-augmented prompt:")
        
        result = pipeline.run(args.question, mode=args.mode)
        print("\n" + "=" * 50)
        print("MEDICAL ASSISTANT RESPONSE")
        print("=" * 50)
        print(result)


if __name__ == "__main__":
    main()
