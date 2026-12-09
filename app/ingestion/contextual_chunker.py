"""
Contextual Chunker for Medical Hybrid RAG.

Prepends a brief, factual 1-2 sentence document & section context header to each
chunk using the existing LLM client before embedding and BM25 indexing.
Stores both `original_text` (clean, used for citations/UI) and `enriched_text`
(used by FAISSVectorStore and BM25Retriever) so citations stay exact while
retrieval gains full situational context.

Includes disk/in-memory caching and deterministic metadata fallback if the LLM
is unavailable or rate-limited.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import time
from typing import Any, Dict, List, Optional

from .document_processor import DocumentProcessor, SUPPORTED_EXTENSIONS, extract_clinical_metadata


def _strip_thinking(text: str) -> str:
    return re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL | re.IGNORECASE).strip()


class ContextualChunker:
    """Generates factual contextual headers per chunk for Contextual Retrieval."""

    CONTEXT_PROMPT = (
        "You are preparing a chunk from a medical document for search indexing.\n"
        "Write a concise, strictly factual 1-2 sentence context header identifying "
        "which document, patient record (if any), and clinical section this chunk belongs to, "
        "and what key measurements or topics it covers.\n\n"
        "Rules:\n"
        "1. Rely ONLY on the document metadata/excerpt and chunk text provided below.\n"
        "2. Do NOT invent any clinical facts, diagnoses, or values not explicitly present.\n"
        "3. Output ONLY the 1-2 sentence context header as plain text.\n\n"
        "Document Source: {source}\n"
        "Patient / Document ID: {patient_id}\n"
        "Section Heading: {section}\n"
        "Document Opening Summary:\n{doc_intro}\n\n"
        "Chunk Text:\n{chunk_text}\n\n"
        "Context Header:"
    )

    def __init__(
        self,
        llm=None,
        chunk_size: int = 768,
        chunk_overlap: int = 128,
        cache_path: Optional[str] = None,
        min_interval_s: float = 0.35,
    ):
        self.llm = llm
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self._base_processor = DocumentProcessor(
            chunk_size=chunk_size, chunk_overlap=chunk_overlap
        )
        self.min_interval_s = min_interval_s
        self._last_llm_call = 0.0

        default_cache = os.path.abspath(
            os.path.join(os.path.dirname(__file__), "../../data/vectorstore/contextual_cache.json")
        )
        self.cache_path = cache_path or default_cache
        self._cache: Dict[str, str] = self._load_cache()

    def _load_cache(self) -> Dict[str, str]:
        if self.cache_path and os.path.exists(self.cache_path):
            try:
                with open(self.cache_path, "r", encoding="utf-8") as f:
                    return json.load(f)
            except Exception:
                return {}
        return {}

    def _save_cache(self):
        if not self.cache_path:
            return
        try:
            os.makedirs(os.path.dirname(self.cache_path), exist_ok=True)
            with open(self.cache_path, "w", encoding="utf-8") as f:
                json.dump(self._cache, f, ensure_ascii=False, indent=2)
        except Exception:
            pass

    @staticmethod
    def _fallback_header(meta: Dict[str, Any], source: str) -> str:
        """Deterministic, zero-hallucination header when LLM is unavailable or rate-limited."""
        fname = os.path.basename(source) or "medical document"
        parts = [f"From document '{fname}'"]
        if meta.get("patient_id"):
            parts.append(f"for patient record {meta['patient_id']}")
        elif meta.get("document_id"):
            parts.append(f"for record {meta['document_id']}")
        if meta.get("section"):
            parts.append(f"under section '{meta['section']}'")
        if meta.get("page_number"):
            parts.append(f"(page {meta['page_number']})")
        return " ".join(parts) + "."

    def _generate_header(
        self,
        chunk_text: str,
        doc_intro: str,
        source: str,
        meta: Dict[str, Any],
    ) -> str:
        cache_key = hashlib.sha256(
            f"{os.path.basename(source)}|{meta.get('document_id')}|{chunk_text}".encode("utf-8")
        ).hexdigest()

        if cache_key in self._cache:
            return self._cache[cache_key]

        if self.llm is None:
            return self._fallback_header(meta, source)

        prompt = self.CONTEXT_PROMPT.format(
            source=os.path.basename(source) or "unknown",
            patient_id=meta.get("patient_id") or meta.get("document_id") or "N/A",
            section=meta.get("section") or "General",
            doc_intro=doc_intro[:500],
            chunk_text=chunk_text,
        )

        # Gentle rate-limit pacing
        elapsed = time.perf_counter() - self._last_llm_call
        if elapsed < self.min_interval_s:
            time.sleep(self.min_interval_s - elapsed)

        header = ""
        for attempt in range(2):
            try:
                self._last_llm_call = time.perf_counter()
                raw = self.llm.generate(prompt)
                cleaned = _strip_thinking(raw)
                cleaned = re.sub(r"^(context\s*header\s*:\s*)", "", cleaned, flags=re.IGNORECASE).strip()
                if cleaned:
                    header = " ".join(cleaned.splitlines()).strip()
                    break
            except Exception as e:
                if attempt == 0 and "429" in str(e):
                    time.sleep(2.0)
                    continue
                break

        if not header:
            header = self._fallback_header(meta, source)

        self._cache[cache_key] = header
        return header

    def chunk_text(self, text: str, source: str = "") -> List[Dict[str, Any]]:
        """Split *text* into chunks and enrich each with a factual context header."""
        base_chunks = self._base_processor.chunk_text(text, source=source)
        doc_intro = text[:600].strip()
        fname = os.path.basename(source) or "doc"

        enriched_chunks: List[Dict[str, Any]] = []
        for idx, ch in enumerate(base_chunks):
            original_text = ch["text"]
            meta = extract_clinical_metadata(
                original_text,
                source=source,
                prior_context=text[: ch.get("char_start", 0)],
            )
            header = self._generate_header(
                chunk_text=original_text,
                doc_intro=doc_intro,
                source=source,
                meta=meta,
            )
            enriched_text = f"[Context: {header}]\n{original_text}"
            enriched_chunks.append(
                {
                    "chunk_id": f"{fname}::contextual::{idx}",
                    "text": original_text,
                    "original_text": original_text,
                    "enriched_text": enriched_text,
                    "context_header": header,
                    "source": source,
                    "char_start": ch.get("char_start", 0),
                    "chunking_strategy": "contextual",
                    **meta,
                }
            )

        self._save_cache()
        return enriched_chunks

    def process_file(self, filepath: str) -> List[Dict[str, Any]]:
        raw = self._base_processor.load_file(filepath)
        return self.chunk_text(raw, source=filepath)

    def process_directory(self, directory: str) -> List[Dict[str, Any]]:
        all_chunks: List[Dict[str, Any]] = []
        for root, _, filenames in os.walk(directory):
            for fname in sorted(filenames):
                if os.path.splitext(fname)[-1].lower() in SUPPORTED_EXTENSIONS:
                    all_chunks.extend(self.process_file(os.path.join(root, fname)))
        return all_chunks
