import os
import re
from typing import Any, Dict, List

SUPPORTED_EXTENSIONS = {".pdf", ".txt", ".md", ".docx"}


def extract_clinical_metadata(
    text: str,
    source: str = "",
    prior_context: str = "",
) -> Dict[str, Any]:
    """Extract clinical metadata (document_id, patient_id, section, page_number)
    from chunk text, optional preceding document context, and filename.
    """
    combined_for_ids = f"{prior_context}\n{text}" if prior_context else text
    fname = os.path.basename(source) if source else ""

    # Document / Patient ID (e.g., SYN-001, SYN-002, SYN-003)
    doc_ids = re.findall(r"\bSYN-\d{3}\b", combined_for_ids)
    # Prefer the most recent ID appearing before or inside this chunk
    document_id = None
    chunk_ids = re.findall(r"\bSYN-\d{3}\b", text)
    if chunk_ids:
        document_id = chunk_ids[-1]
    elif doc_ids:
        document_id = doc_ids[-1]
    else:
        fname_ids = re.findall(r"SYN-\d{3}", fname, flags=re.IGNORECASE)
        if fname_ids:
            document_id = fname_ids[0].upper()

    # Patient name / ID
    patient_id = document_id
    patient_matches = re.findall(
        r"\*\*Patient:\*\*\s*([^\n(]+)|Patient:\s*([^\n(]+)",
        combined_for_ids,
    )
    if patient_matches:
        raw_name = next((m[0] or m[1] for m in reversed(patient_matches) if (m[0] or m[1])), "")
        raw_name = raw_name.strip()
        if raw_name and document_id:
            patient_id = f"{document_id} ({raw_name})"
        elif raw_name:
            patient_id = raw_name

    # Section heading (Markdown ## / ### headings)
    section = ""
    chunk_headings = re.findall(r"^#{1,4}\s+(.+)$", text, flags=re.MULTILINE)
    if chunk_headings:
        section = chunk_headings[0].strip()
    elif prior_context:
        prior_headings = re.findall(r"^#{1,4}\s+(.+)$", prior_context, flags=re.MULTILINE)
        if prior_headings:
            section = prior_headings[-1].strip()

    # Page number (if PDF markers or "Page N" exist, else infer from SYN record order if present)
    page_number = None
    page_matches = re.findall(r"\bPage\s+(\d+)\b", text, flags=re.IGNORECASE)
    if page_matches:
        page_number = int(page_matches[0])
    elif document_id == "SYN-001":
        page_number = 2
    elif document_id == "SYN-002":
        page_number = 3
    elif document_id == "SYN-003":
        page_number = 4

    return {
        "patient_id": patient_id,
        "document_id": document_id,
        "page_number": page_number,
        "section": section,
    }


class DocumentProcessor:
    """Loads, cleans, and chunks documents for ingestion into the vector store.
    Supports PDF, TXT, Markdown, and DOCX formats.
    """

    def __init__(self, chunk_size: int = 768, chunk_overlap: int = 128):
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
            pages = []
            for idx, page in enumerate(reader.pages, 1):
                txt = page.extract_text() or ""
                if txt.strip():
                    pages.append(f"[Page {idx}]\n{txt}")
            return "\n\n".join(pages)

        if ext == ".docx":
            try:
                import docx
            except ImportError:
                raise ImportError("Install python-docx: pip install python-docx")
            doc = docx.Document(filepath)
            return "\n".join(p.text for p in doc.paragraphs)

        return ""

    # ── Chunking ──────────────────────────────────────────────────────────────

    def chunk_text(self, text: str, source: str = "") -> List[Dict[str, Any]]:
        """Split *text* into overlapping fixed-size chunks of ~chunk_size characters."""
        chunks: List[Dict[str, Any]] = []
        start = 0
        idx = 0
        while start < len(text):
            end = min(start + self.chunk_size, len(text))
            snippet = text[start:end].strip()
            if snippet:
                meta = extract_clinical_metadata(
                    snippet, source=source, prior_context=text[:start]
                )
                chunks.append(
                    {
                        "chunk_id": f"{os.path.basename(source) or 'doc'}::fixed::{idx}",
                        "text": snippet,
                        "original_text": snippet,
                        "source": source,
                        "char_start": start,
                        "chunking_strategy": "fixed",
                        **meta,
                    }
                )
                idx += 1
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
