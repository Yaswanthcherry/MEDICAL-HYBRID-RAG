import os
from typing import List, Dict, Any

SUPPORTED_EXTENSIONS = {".pdf", ".txt", ".md", ".docx"}


class DocumentProcessor:
    """Loads, cleans, and chunks documents for ingestion into the vector store.
    Supports PDF, TXT, Markdown, and DOCX formats.
    """

    def __init__(self, chunk_size: int = 512, chunk_overlap: int = 64):
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap

    # ── Loading ───────────────────────────────────────────────────────────────

    def load_file(self, filepath: str) -> str:
        """Load raw text from a file based on its extension."""
        ext = os.path.splitext(filepath)[-1].lower()
        if ext not in SUPPORTED_EXTENSIONS:
            raise ValueError(f"Unsupported file type: {ext}")

        if ext in {".txt", ".md"}:
            with open(filepath, "r", encoding="utf-8") as f:
                return f.read()

        if ext == ".pdf":
            try:
                from pypdf import PdfReader
            except ImportError:
                raise ImportError("Install pypdf: pip install pypdf")
            reader = PdfReader(filepath)
            return "\n".join(page.extract_text() or "" for page in reader.pages)

        if ext == ".docx":
            try:
                import docx
            except ImportError:
                raise ImportError("Install python-docx: pip install python-docx")
            doc = docx.Document(filepath)
            return "\n".join(p.text for p in doc.paragraphs)

        return ""  # unreachable, kept for type checkers

    # ── Chunking ──────────────────────────────────────────────────────────────

    def chunk_text(self, text: str, source: str = "") -> List[Dict[str, Any]]:
        """Split *text* into overlapping chunks of ~chunk_size characters."""
        chunks: List[Dict[str, Any]] = []
        start = 0
        while start < len(text):
            end = min(start + self.chunk_size, len(text))
            snippet = text[start:end].strip()
            if snippet:
                chunks.append({"text": snippet, "source": source, "char_start": start})
            start += self.chunk_size - self.chunk_overlap
        return chunks

    # ── Entry points ──────────────────────────────────────────────────────────

    def process_file(self, filepath: str) -> List[Dict[str, Any]]:
        """Load and chunk a single file."""
        return self.chunk_text(self.load_file(filepath), source=filepath)

    def process_directory(self, directory: str) -> List[Dict[str, Any]]:
        """Recursively process all supported files in *directory*."""
        all_chunks: List[Dict[str, Any]] = []
        for root, _, filenames in os.walk(directory):
            for fname in filenames:
                if os.path.splitext(fname)[-1].lower() in SUPPORTED_EXTENSIONS:
                    all_chunks.extend(self.process_file(os.path.join(root, fname)))
        return all_chunks
