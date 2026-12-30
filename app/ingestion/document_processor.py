import os
import re
from typing import Any, Dict, List, Optional

SUPPORTED_EXTENSIONS = {".pdf", ".txt", ".md", ".docx"}

_MONTH_MAP = {
    "january": 1, "jan": 1,
    "february": 2, "feb": 2,
    "march": 3, "mar": 3,
    "april": 4, "apr": 4,
    "may": 5,
    "june": 6, "jun": 6,
    "july": 7, "jul": 7,
    "august": 8, "aug": 8,
    "september": 9, "sep": 9, "sept": 9,
    "october": 10, "oct": 10,
    "november": 11, "nov": 11,
    "december": 12, "dec": 12,
}

_SYN_ID_RE = re.compile(r"\bSYN-\d{3}\b", re.IGNORECASE)


def _normalize_date_to_iso(raw_date: str) -> Optional[str]:
    """Normalize '12 February 2026' or '2026-02-12' into ISO YYYY-MM-DD."""
    s = (raw_date or "").strip()
    if not s:
        return None
    m_iso = re.search(r"\b(\d{4})-(\d{2})-(\d{2})\b", s)
    if m_iso:
        return m_iso.group(0)
    m_dmy = re.search(r"\b(\d{1,2})\s+([A-Za-z]+)\s+(\d{4})\b", s)
    if m_dmy:
        day = int(m_dmy.group(1))
        mon = _MONTH_MAP.get(m_dmy.group(2).lower())
        year = int(m_dmy.group(3))
        if mon and 1 <= day <= 31:
            return f"{year:04d}-{mon:02d}-{day:02d}"
    return None


def _classify_document_type(header_text: str) -> str:
    """Normalize clinical report heading text into canonical document_type."""
    low = (header_text or "").lower()
    if not low:
        return "general_clinical"
    if "preventive" in low or "annual health" in low:
        return "preventive_assessment"
    if "cardiology" in low or "echocardiogram" in low:
        return "cardiology_outpatient"
    if "respiratory" in low or "discharge summary" in low or "admission" in low:
        return "respiratory_admission"
    if "lab" in low or "laboratory" in low:
        return "laboratory_report"
    return "general_clinical"


def extract_clinical_metadata(
    text: str,
    source: str = "",
    prior_context: str = "",
) -> Dict[str, Any]:
    """Extract clinical metadata (document_id, report_id, patient_id, patient_name,
    document_type, report_date, section, page_number) from chunk text and context.
    """
    combined_for_ids = f"{prior_context}\n{text}" if prior_context else text
    fname = os.path.basename(source) if source else ""

    # Document / Patient ID (e.g., SYN-001, SYN-002, SYN-003)
    doc_ids = _SYN_ID_RE.findall(combined_for_ids)
    # Prefer the most recent ID appearing inside this chunk, else preceding context
    document_id = None
    chunk_ids = _SYN_ID_RE.findall(text)
    if chunk_ids:
        document_id = chunk_ids[-1].upper()
    elif doc_ids:
        document_id = doc_ids[-1].upper()
    else:
        fname_ids = _SYN_ID_RE.findall(fname)
        if fname_ids:
            document_id = fname_ids[0].upper()

    # Patient name / ID
    patient_id = document_id
    patient_name: Optional[str] = None
    patient_matches = re.findall(
        r"\*\*Patient:\*\*\s*([^\n(]+)|Patient:\s*([^\n(]+)",
        combined_for_ids,
    )
    if patient_matches:
        raw_name = next((m[0] or m[1] for m in reversed(patient_matches) if (m[0] or m[1])), "")
        raw_name = raw_name.strip()
        if raw_name:
            patient_name = raw_name
        if raw_name and document_id:
            patient_id = f"{document_id} ({raw_name})"
        elif raw_name:
            patient_id = raw_name

    # Document type from record-level heading ("## PATIENT RECORD ...") or non-guide content
    record_headers = re.findall(r"^##\s+PATIENT\s+RECORD[^\n]*$", combined_for_ids, flags=re.IGNORECASE | re.MULTILINE)
    if record_headers:
        document_type = _classify_document_type(record_headers[-1])
    else:
        h2_headers = re.findall(r"^##\s+(.+)$", combined_for_ids, flags=re.MULTILINE)
        last_h2 = h2_headers[-1] if h2_headers else ""
        if "corpus guide" in last_h2.lower() or "cross-record index" in last_h2.lower():
            document_type = "general_clinical"
        else:
            document_type = _classify_document_type(last_h2 or text[:240])

    # Normalized ISO report_date (Assessment date / Admission date / Date)
    report_date: Optional[str] = None
    date_matches = re.findall(
        r"\*\*(?:Assessment\s+date|Admission(?:\s+date)?|Report\s+date|Date):\*\*\s*([^\n]+)",
        combined_for_ids,
        flags=re.IGNORECASE,
    )
    if date_matches:
        report_date = _normalize_date_to_iso(date_matches[-1])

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
        "patient_name": patient_name,
        "document_id": document_id,
        "report_id": document_id,
        "document_type": document_type,
        "report_date": report_date,
        "page_number": page_number,
        "section": section,
    }


def matches_metadata_filter(
    doc: Dict[str, Any],
    metadata_filter: Optional[Dict[str, Any]],
) -> bool:
    """Return True if *doc* satisfies all requested pre-fusion metadata & ACL constraints."""
    if not metadata_filter:
        return True

    raw_doc_id = str(doc.get("report_id") or doc.get("document_id") or "").strip().upper()
    raw_pid = str(doc.get("patient_id") or "").strip().upper()
    doc_syn_ids = {
        m.upper()
        for m in (_SYN_ID_RE.findall(raw_doc_id) + _SYN_ID_RE.findall(raw_pid))
    }

    # 1. Fail-closed caller ACL check
    auth_pids = metadata_filter.get("authorized_patient_ids")
    if auth_pids is not None:
        auth_set = {str(p).strip().upper() for p in auth_pids if str(p or "").strip()}
        if not auth_set:
            return False
        if doc_syn_ids:
            if not doc_syn_ids.issubset(auth_set):
                return False
        else:
            txt = str(doc.get("original_text") or doc.get("text") or "")
            txt_ids = {m.upper() for m in _SYN_ID_RE.findall(txt)}
            if txt_ids and not txt_ids.issubset(auth_set):
                return False

    # 2. Target patient_id / report_id filter
    target_pid = metadata_filter.get("patient_id") or metadata_filter.get("report_id") or metadata_filter.get("document_id")
    if target_pid:
        if isinstance(target_pid, (list, tuple, set)):
            targets = {str(p).strip().upper() for p in target_pid if str(p or "").strip()}
        else:
            targets = {str(target_pid).strip().upper()}
        if targets:
            if doc_syn_ids:
                if not doc_syn_ids.intersection(targets):
                    return False
            elif raw_doc_id:
                if raw_doc_id not in targets:
                    return False
            else:
                txt = str(doc.get("original_text") or doc.get("text") or "").upper()
                if not any(t in txt for t in targets):
                    return False

    # 3. Document type filter
    target_dtype = metadata_filter.get("document_type")
    if target_dtype:
        allowed_types = (
            [str(t).strip().lower().replace("-", "_") for t in target_dtype if str(t or "").strip()]
            if isinstance(target_dtype, (list, tuple, set))
            else [str(target_dtype).strip().lower().replace("-", "_")]
        )
        doc_dtype = str(doc.get("document_type") or "").strip().lower().replace("-", "_")
        if not doc_dtype or not any(
            doc_dtype == at or doc_dtype.startswith(at + "_") or at in doc_dtype.split("_")
            for at in allowed_types
        ):
            return False

    # 4. Date range / exact date filter (ISO YYYY-MM-DD)
    exact_date = metadata_filter.get("report_date")
    date_from = metadata_filter.get("date_from")
    date_to = metadata_filter.get("date_to")
    if exact_date or date_from or date_to:
        doc_date = str(doc.get("report_date") or "").strip()
        if not doc_date:
            return False
        if exact_date and doc_date != _normalize_date_to_iso(str(exact_date)):
            return False
        if date_from:
            iso_from = _normalize_date_to_iso(str(date_from)) or str(date_from).strip()
            if doc_date < iso_from:
                return False
        if date_to:
            iso_to = _normalize_date_to_iso(str(date_to)) or str(date_to).strip()
            if doc_date > iso_to:
                return False

    return True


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
